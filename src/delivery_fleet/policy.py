"""Controllers: learned scoring networks and the hand-written baselines.

A controller scores options; it never touches the simulator's state.  The
learned controller is a pair of small MLPs stored as one flat genome, which is
what the evolutionary side mutates and what the PyTorch learner differentiates.
Inference here is plain NumPy so rollout workers never import torch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sim import FEATURES, ROUTE_FEATURES


@dataclass(frozen=True)
class NetSpec:
    """One-hidden-layer scorers: a task head and a route head."""

    task_hidden: int = 32
    route_hidden: int = 24

    @property
    def task_size(self) -> int:
        return FEATURES * self.task_hidden + 2 * self.task_hidden + 1

    @property
    def route_size(self) -> int:
        return ROUTE_FEATURES * self.route_hidden + 2 * self.route_hidden + 1

    @property
    def size(self) -> int:
        return self.task_size + self.route_size

    def split(self, genome: np.ndarray):
        """Views (W1, b1, w2, b2) for the task head and the route head."""
        out, offset = [], 0
        for n_in, hidden in ((FEATURES, self.task_hidden), (ROUTE_FEATURES, self.route_hidden)):
            w1 = genome[offset:offset + n_in * hidden].reshape(n_in, hidden)
            offset += n_in * hidden
            b1 = genome[offset:offset + hidden]
            offset += hidden
            w2 = genome[offset:offset + hidden]
            offset += hidden
            b2 = genome[offset]
            offset += 1
            out.append((w1, b1, w2, b2))
        return out

    def init_scale(self) -> np.ndarray:
        """Per-parameter standard deviation for a sensible random initialisation."""
        scale = np.empty(self.size)
        offset = 0
        for n_in, hidden in ((FEATURES, self.task_hidden), (ROUTE_FEATURES, self.route_hidden)):
            scale[offset:offset + n_in * hidden] = 1.0 / np.sqrt(n_in)
            offset += n_in * hidden
            scale[offset:offset + hidden] = 0.1
            offset += hidden
            scale[offset:offset + hidden] = 1.0 / np.sqrt(hidden)
            offset += hidden
            scale[offset] = 0.1
            offset += 1
        return scale


class NeuralController:
    """Greedy (optionally epsilon-greedy) controller over a flat genome."""

    name = "neural"

    def __init__(self, genome: np.ndarray, spec: NetSpec, epsilon: float = 0.0, rng=None) -> None:
        self.spec = spec
        self.task, self.route = spec.split(np.asarray(genome, dtype=np.float64))
        self.epsilon = epsilon
        self.rng = rng

    def task_scores(self, feats, mask, sim=None, robot=None):
        if self.epsilon and self.rng.random() < self.epsilon:
            return self.rng.random(len(feats))
        w1, b1, w2, b2 = self.task
        return np.tanh(feats @ w1 + b1) @ w2 + b2

    def route_scores(self, feats, count, sim=None, robot=None, cands=None):
        if self.epsilon and self.rng.random() < self.epsilon * 0.5:
            return self.rng.random(len(feats))
        w1, b1, w2, b2 = self.route
        return np.tanh(feats[:, :ROUTE_FEATURES] @ w1 + b1) @ w2 + b2


class RandomController:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def task_scores(self, feats, mask, sim=None, robot=None):
        return self.rng.random(len(feats))

    def route_scores(self, feats, count, sim=None, robot=None, cands=None):
        return self.rng.random(len(feats))


class GreedyController:
    """Selfish nearest-order rule with free-flow shortest routes.

    What a robot does when it only thinks about itself: grab the closest
    package, take the nominally shortest aisle, charge when the battery is low.
    """

    name = "greedy"

    def task_scores(self, feats, mask, sim=None, robot=None):
        scores = -feats[:, 3].astype(np.float64)                 # nearest pickup
        low = feats[0, 13] < 0.25
        scores[-2] = 100.0 if low else -50.0                     # charge
        scores[-1] = -60.0                                       # wait
        return scores

    def route_scores(self, feats, count, sim=None, robot=None, cands=None):
        return -feats[:, 0].astype(np.float64)                   # no detours, ever


class DispatchController:
    """Hand-tuned dispatcher: priority- and deadline-aware bids, live-traffic routing.

    The strongest classical baseline.  Its task score is a marginal-value bid
    (what the delivery is worth, minus the time it ties the robot up, minus a
    penalty when a team-mate is better placed), and its router runs Dijkstra
    over the *whole floor's* current congestion.  The learned policy is given the
    same estimate as one of its route features, so neither has an information edge.
    """

    name = "dispatch"
    # priority, urgency-at-risk, time to pickup, delivery time, contention, age,
    # charge-below, top-up-below (when nothing else to do)
    WEIGHTS = (2.11, 0.05, 4.22, 1.07, 0.66, 0.06, 0.09, 0.62)   # tuned by CEM search on training seeds

    def __init__(self, weights=None) -> None:
        self.w = tuple(weights) if weights is not None else self.WEIGHTS

    def task_scores(self, feats, mask, sim=None, robot=None):
        w = self.w
        f = feats.astype(np.float64)
        value = 1.0 + w[0] * f[:, 5]
        at_risk = np.clip(0.5 - f[:, 6], 0.0, 1.0)                # slack running out
        scores = value * (1.0 + w[1] * at_risk) - w[2] * f[:, 3] - w[3] * f[:, 4] - w[4] * f[:, 8] + w[5] * f[:, 7]
        battery = f[0, 13]
        has_task = bool(mask[:-2].any())
        scores[-2] = 50.0 if battery < w[6] or (not has_task and battery < w[7]) else -50.0
        scores[-1] = -40.0
        return scores

    def route_scores(self, feats, count, sim=None, robot=None, cands=None):
        scores = np.full(len(feats), -np.inf)
        live = sim.live_times_to(robot.target)
        for i, (_, nb, eid, direction) in enumerate(cands):
            scores[i] = -(sim.edge_time(eid, direction) + live[nb])
        return scores


def make_controllers(kind: str, n_robots: int, genomes=None, spec: NetSpec | None = None,
                     epsilon: float = 0.0, seed: int = 0) -> list:
    """Build one controller per robot.

    ``genomes`` is an array of shape [species, genome]; robot ``i`` runs species
    ``i % species``, so a team trained with eight robots still drives twelve.
    """
    if kind == "neural":
        spec = spec or NetSpec()
        genomes = np.atleast_2d(genomes)
        rng = np.random.default_rng([seed, 31337]) if epsilon else None
        shared = [NeuralController(g, spec, epsilon, rng) for g in genomes]
        return [shared[i % len(shared)] for i in range(n_robots)]
    if kind == "random":
        return [RandomController(seed * 1000 + i) for i in range(n_robots)]
    single = {"greedy": GreedyController, "dispatch": DispatchController}[kind]()
    return [single] * n_robots
