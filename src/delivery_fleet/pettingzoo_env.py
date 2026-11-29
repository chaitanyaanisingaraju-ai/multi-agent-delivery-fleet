"""PettingZoo ``ParallelEnv`` over the fleet's task-allocation decisions.

This is the standard multi-agent interface to the same simulator, so MARL
libraries built on PettingZoo (MAPPO, QMIX, ...) can be pointed at it.

Each ``step`` resolves the pending task decisions with the supplied actions and
then advances the floor until some robot is idle again.  A robot that is busy at
that moment has only the no-op "wait" slot unmasked, and its action is ignored.
Aisle choices in between are made by a built-in router (``router="dispatch"``
for congestion-aware routing, ``"greedy"`` for free-flow shortest paths).

    observation  {"observation": Box(K * F), "action_mask": MultiBinary(K)}
    action       Discrete(K): K-2 candidate packages, then "charge", then "wait"
    reward       the robot's blended individual/team reward since its last step
"""

from __future__ import annotations

import functools

import gymnasium
import numpy as np
from pettingzoo import ParallelEnv

from .floor import FloorConfig, TrafficConfig
from .policy import DispatchController, GreedyController
from .rollout import get_floor
from .sim import FEATURES, FleetSim, SimConfig


class DeliveryFleetEnv(ParallelEnv):
    metadata = {"name": "delivery_fleet_v0", "render_modes": []}

    def __init__(self, sim_config: SimConfig | None = None, floor_config: FloorConfig | None = None,
                 traffic_config: TrafficConfig | None = None, router: str = "dispatch") -> None:
        self.cfg = sim_config or SimConfig()
        self.floor = get_floor(floor_config or FloorConfig())
        self.traffic_config = traffic_config
        self.router = DispatchController() if router == "dispatch" else GreedyController()
        self.possible_agents = [f"robot_{i}" for i in range(self.cfg.n_robots)]
        self.agents: list[str] = []
        self.K = self.cfg.k_options
        self.sim: FleetSim | None = None
        self._pending: dict[int, tuple] = {}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return gymnasium.spaces.Dict({
            "observation": gymnasium.spaces.Box(-5.0, 5.0, (self.K * FEATURES,), np.float32),
            "action_mask": gymnasium.spaces.MultiBinary(self.K),
        })

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return gymnasium.spaces.Discrete(self.K)

    # ------------------------------------------------------------------
    def _observe(self) -> dict:
        wait_only = np.zeros(self.K, dtype=np.int8)
        wait_only[-1] = 1
        obs = {}
        for i, agent in enumerate(self.possible_agents):
            item = self._pending.get(i)
            if item is None:
                obs[agent] = {"observation": np.zeros(self.K * FEATURES, np.float32), "action_mask": wait_only.copy()}
            else:
                obs[agent] = {"observation": np.clip(item[1].reshape(-1), -5.0, 5.0),
                              "action_mask": item[2].astype(np.int8)}
        return obs

    def _advance_to_decision(self) -> None:
        sim = self.sim
        self._pending = {}
        while not sim.done:
            sim.advance()
            pending = sim.pending()
            if pending:
                self._pending = {p[0].id: p for p in pending}
                return

    def reset(self, seed: int | None = None, options: dict | None = None):
        self.agents = list(self.possible_agents)
        self.sim = FleetSim(self.floor, self.cfg, [self.router] * self.cfg.n_robots, seed=seed or 0,
                            traffic_config=self.traffic_config)
        self._marks = [0.0] * self.cfg.n_robots
        self._team_mark = 0.0
        self._advance_to_decision()
        return self._observe(), {a: {} for a in self.agents}

    def step(self, actions: dict):
        sim, cfg = self.sim, self.cfg
        if self._pending:
            pending = list(self._pending.values())
            scores = []
            for robot, _, mask, _ in pending:
                action = int(actions.get(self.possible_agents[robot.id], self.K - 1))
                one_hot = np.zeros(self.K)
                one_hot[action if mask[action] else self.K - 1] = 1.0
                scores.append(one_hot)
            sim.resolve(pending, scores)
        self._advance_to_decision()
        team = (sim.team_cum - self._team_mark) / cfg.n_robots
        self._team_mark = sim.team_cum
        rewards = {}
        for i, agent in enumerate(self.possible_agents):
            own = sim.robots[i].total - self._marks[i]
            self._marks[i] = sim.robots[i].total
            rewards[agent] = float((1.0 - cfg.team_weight) * own + cfg.team_weight * team)
        done = sim.done
        obs = self._observe()
        terminations = {a: False for a in self.possible_agents}
        truncations = {a: done for a in self.possible_agents}
        infos = {a: {} for a in self.possible_agents}
        if done:
            infos = {a: {"metrics": sim.metrics()} for a in self.possible_agents}
            self.agents = []
        return obs, rewards, terminations, truncations, infos


def parallel_env(**kwargs) -> DeliveryFleetEnv:
    return DeliveryFleetEnv(**kwargs)
