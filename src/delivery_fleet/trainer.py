"""Training: cooperative coevolution of CEM populations, hybridised with CEM-RL.

Methods (``TrainConfig.method``)

``ccem_rl``  the headline.  One CEM *species* per robot.  Teams are formed by
             drawing one individual from every species, and each individual is
             scored by how the *fleet* did with it on board (cooperative
             coevolution).  Half of every species takes policy-gradient steps
             against a shared critic before evaluation (CEM-RL).
``ccem``     ablation: the same coevolution with the gradient half switched off.
``cem_rl``   ablation: CEM-RL with a single population -- every robot runs the
             same policy, so there is no coevolution.
``dqn``      the conventional RL baseline: independent Double-DQN learners with
             shared parameters and epsilon-greedy exploration, no evolution.

Modes (``TrainConfig.mode``)

``cooperative``  auction protocol, fitness = fleet score.
``competitive``  race protocol,    fitness = the robot's own score.
``mixed``        auction protocol, fitness = half fleet, half own.

Every method spends the same number of episodes per generation.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

import numpy as np

from .floor import FloorConfig
from .policy import NetSpec
from .rollout import Runner
from .sim import SimConfig

MODES = {"cooperative": ("auction", 1.0), "competitive": ("race", 0.0), "mixed": ("auction", 0.5)}
LOG_FIELDS = ["generation", "episodes", "train_mean", "train_best", "val_score", "val_delivered", "val_on_time",
              "val_urgent_on_time", "val_energy_per_delivery", "val_wasted_trips", "val_fairness", "critic_loss",
              "sigma", "buffer", "seconds"]


@dataclass(frozen=True)
class TrainConfig:
    method: str = "ccem_rl"
    mode: str = "cooperative"
    generations: int = 120
    population: int = 12             # individuals per species
    collaborations: int = 2          # shifts (seeds) each individual is evaluated on per generation
    recorded_episodes: int = 32      # rollouts per generation whose transitions feed the critic
    shared_fraction: float = 0.5     # coevolution: share of the run spent on the common warm start
    specialise_sigma: float = 0.15   # search width (x init scale) once robots get their own species
    dqn_episodes: int = 64           # dqn only: episodes per generation, all recorded
    elite_fraction: float = 0.5
    sigma_init: float = 1.0          # in units of the per-parameter initialisation scale
    noise_init: float = 0.10
    noise_final: float = 0.01
    noise_decay: float = 0.97
    rl_fraction: float = 0.5
    rl_warmup: int = 2
    actor_steps: int = 15
    actor_lr: float = 3e-3
    critic_updates: int = 300
    critic_lr: float = 1e-3
    critic_hidden: int = 64
    batch_size: int = 256
    buffer_capacity: int = 120_000
    epsilon_start: float = 0.4       # dqn only
    epsilon_final: float = 0.05
    validate_every: int = 5
    validation_seeds: tuple[int, ...] = (9001, 9002, 9003, 9004, 9005, 9006)
    episode_seed_start: int = 1000
    seed: int = 7
    workers: int = 0

    @property
    def uses_rl(self) -> bool:
        return self.method in ("ccem_rl", "cem_rl", "dqn")

    @property
    def coevolves(self) -> bool:
        return self.method in ("ccem_rl", "ccem")


class CEM:
    """Diagonal-covariance cross-entropy method over one species' genome."""

    def __init__(self, scale: np.ndarray, cfg: TrainConfig, rng: np.random.Generator, population: int) -> None:
        self.scale, self.cfg, self.rng, self.population = scale, cfg, rng, population
        self.mu = np.zeros_like(scale)
        self.var = (cfg.sigma_init * scale) ** 2
        self.noise = cfg.noise_init
        n_elite = max(2, int(round(population * cfg.elite_fraction)))
        weights = np.log(n_elite + 1.0) - np.log(np.arange(1, n_elite + 1))
        self.weights = weights / weights.sum()

    def ask(self) -> np.ndarray:
        return self.mu + np.sqrt(self.var) * self.rng.standard_normal((self.population, len(self.mu)))

    def tell(self, samples: np.ndarray, fitness: np.ndarray) -> None:
        elite = samples[np.argsort(-fitness)[:len(self.weights)]]
        old = self.mu
        self.mu = self.weights @ elite
        self.var = self.weights @ (elite - old) ** 2 + (self.noise * self.scale) ** 2
        self.noise = max(self.cfg.noise_final, self.noise * self.cfg.noise_decay)

    @property
    def sigma(self) -> float:
        return float(np.sqrt(self.var).mean())


def save_team(path: Path, genomes: np.ndarray, spec: NetSpec, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), genomes=genomes, task_hidden=spec.task_hidden,
                        route_hidden=spec.route_hidden)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))


def load_team(path: Path) -> tuple[np.ndarray, NetSpec, dict]:
    path = Path(path)
    data = np.load(path.with_suffix(".npz"))
    spec = NetSpec(int(data["task_hidden"]), int(data["route_hidden"]))
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return data["genomes"], spec, meta


class Trainer:
    def __init__(self, cfg: TrainConfig, sim: SimConfig | None = None, floor: FloorConfig | None = None,
                 model_path: Path | None = None, log_path: Path | None = None, verbose: bool = True) -> None:
        if cfg.mode not in MODES or cfg.method not in ("ccem_rl", "ccem", "cem_rl", "cem", "dqn"):
            raise ValueError(f"unknown method/mode: {cfg.method}/{cfg.mode}")
        self.cfg = cfg
        protocol, team_weight = MODES[cfg.mode]
        self.sim = replace(sim or SimConfig(), protocol=protocol, team_weight=team_weight)
        self.floor = floor or FloorConfig()
        self.model_path, self.log_path, self.verbose = model_path, log_path, verbose
        self.rng = np.random.default_rng(cfg.seed)
        self.n = self.sim.n_robots
        self.critic_spec = NetSpec(cfg.critic_hidden, cfg.critic_hidden)
        self.spec = self.critic_spec if cfg.method == "dqn" else NetSpec()
        # Equal budget: every evolutionary method runs n_robots * population *
        # collaborations episodes per generation.  With a single shared
        # population the same budget buys more individuals and more seeds each.
        self.budget = self.n * cfg.population * cfg.collaborations
        self.pop = cfg.population * 2
        self.rounds = max(1, self.budget // self.pop)
        self.species = [CEM(self.spec.init_scale(), cfg, self.rng, self.pop)]
        self.learner = None
        if cfg.uses_rl:
            from .learner import Learner   # torch is only needed by the gradient methods
            self.learner = Learner(self.sim.k_options, self.critic_spec, cfg.buffer_capacity, cfg.critic_lr,
                                   seed=cfg.seed)
        self.best_score, self.best_team, self.best_generation = -np.inf, None, 0
        self.history: list[dict] = []
        self.episodes = 0

    # ------------------------------------------------------------------
    def _job(self, genomes, seed, **extra) -> dict:
        return dict(floor=self.floor, sim=self.sim, seed=int(seed), kind="neural", genomes=genomes,
                    spec=self.spec, **extra)

    def current_team(self) -> np.ndarray:
        if self.cfg.method == "dqn":
            return self.learner.critic_genome()[None, :]
        return np.stack([s.mu for s in self.species])

    def validate(self, runner: Runner, team: np.ndarray) -> dict:
        results = runner.map([self._job(team, seed) for seed in self.cfg.validation_seeds])
        keys = ("fleet_score", "delivered", "on_time_rate", "urgent_on_time_rate", "energy_per_delivery",
                "wasted_trips", "fairness")
        return {k: float(np.mean([r[k] for r in results])) for k in keys}

    def _specialise(self) -> None:
        """Split the shared population into one species per robot."""
        cfg, shared = self.cfg, self.species[0]
        self.pop, self.rounds = cfg.population, cfg.collaborations
        self.species = []
        for _ in range(self.n):
            species = CEM(shared.scale, cfg, self.rng, self.pop)
            species.mu = shared.mu.copy()
            species.var = np.minimum(shared.var, (cfg.specialise_sigma * shared.scale) ** 2)
            species.noise = min(shared.noise, cfg.specialise_sigma * 0.25)
            self.species.append(species)
        # What a coevolution run ships is its coevolved team: only teams validated
        # after the split are candidates.  (Validation uses 12 shifts and is noisy;
        # without this the "best" team is often a lucky pre-split shared policy,
        # and the run would be indistinguishable from one without coevolution.)
        self.best_score, self.best_team = -np.inf, None
        if self.verbose:
            print(f"--- specialising: {self.n} species, one per robot ---", flush=True)

    def _generation_evolution(self, runner: Runner, generation: int):
        cfg = self.cfg
        if cfg.coevolves and generation == int(cfg.generations * cfg.shared_fraction):
            self._specialise()
        n_sp = len(self.species)
        pop = self.pop
        samples = [s.ask() for s in self.species]
        # Gradient steps only while the population is shared.  There, every
        # robot runs the candidate, so selection reliably discards a gradient
        # step that hurt.  Once each robot has its own species a candidate is
        # one robot in eight: selection is too noisy to filter the steps, and
        # because they all push the same way the means drift toward the
        # critic's own (weaker) greedy policy -- measured: 97 -> 73.
        use_rl = self.learner is not None and n_sp == 1
        if use_rl and generation >= cfg.rl_warmup:
            n_rl = int(round(pop * cfg.rl_fraction))
            flat = np.concatenate([x[:n_rl] for x in samples])
            flat = self.learner.improve_actors(flat, self.spec, cfg.actor_steps, cfg.actor_lr, cfg.batch_size)
            for i, x in enumerate(samples):
                x[:n_rl] = flat[i * n_rl:(i + 1) * n_rl]
        seeds = [cfg.episode_seed_start + generation * self.rounds + c for c in range(self.rounds)]
        jobs = []
        if n_sp > 1:
            # Cooperative coevolution with best collaborators: an individual is
            # judged by the fleet it forms with the current mean of every other
            # species.  All candidates of a round face the same shift (same seed).
            base = np.stack([s.mu for s in self.species])
            for seed in seeds:
                for s in range(n_sp):
                    for k in range(pop):
                        team = base.copy()
                        team[s] = samples[s][k]
                        jobs.append(self._job(team, seed, tag=(s, k)))
        else:
            for seed in seeds:
                for k in range(pop):
                    jobs.append(self._job(samples[0][k][None, :], seed, tag=(0, k)))
        if use_rl:
            for i in self.rng.choice(len(jobs), size=min(len(jobs), cfg.recorded_episodes), replace=False):
                jobs[i]["record"] = True
        results = runner.map(jobs)
        fitness = np.zeros((n_sp, pop))
        w = self.sim.team_weight
        for res in results:
            s, k = res["tag"]
            team_part = res["fleet_score"] / self.n
            own = res["individual"][s] if n_sp > 1 else team_part
            fitness[s, k] += (w * team_part + (1.0 - w) * own) / self.rounds
        for s in range(n_sp):
            self.species[s].tell(samples[s], fitness[s])
        return results

    def _generation_dqn(self, runner: Runner, generation: int):
        cfg = self.cfg
        frac = min(1.0, generation / max(1, cfg.generations * 0.6))
        epsilon = cfg.epsilon_start + frac * (cfg.epsilon_final - cfg.epsilon_start)
        team = self.current_team()
        jobs = [self._job(team, cfg.episode_seed_start + generation * self.rounds + i, record=True, epsilon=epsilon)
                for i in range(cfg.dqn_episodes)]
        return runner.map(jobs)

    def train(self) -> dict:
        cfg = self.cfg
        writer = handle = None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.log_path.open("w", newline="")
            writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
            writer.writeheader()
        start = time.time()
        with Runner(cfg.workers) as runner:
            try:
                for generation in range(cfg.generations):
                    if cfg.method == "dqn":
                        results = self._generation_dqn(runner, generation)
                    else:
                        results = self._generation_evolution(runner, generation)
                    self.episodes += len(results)
                    loss = float("nan")
                    recorded = [res["transitions"] for res in results if "transitions" in res]
                    if self.learner is not None and recorded:
                        for transitions in recorded:
                            self.learner.buffer.add(transitions)
                        updates = cfg.critic_updates * (2 if cfg.method == "dqn" else 1)
                        loss = self.learner.train_critic(updates, cfg.batch_size)
                    scores = np.array([r["fleet_score"] for r in results])
                    row = dict(generation=generation, episodes=self.episodes, train_mean=float(scores.mean()),
                               train_best=float(scores.max()), critic_loss=loss,
                               sigma=float(np.mean([s.sigma for s in self.species])),
                               buffer=self.learner.buffer.size if self.learner else 0,
                               seconds=time.time() - start)
                    last = generation == cfg.generations - 1
                    if generation % cfg.validate_every == 0 or last:
                        team = self.current_team()
                        val = self.validate(runner, team)
                        row.update(val_score=val["fleet_score"], val_delivered=val["delivered"],
                                   val_on_time=val["on_time_rate"], val_urgent_on_time=val["urgent_on_time_rate"],
                                   val_energy_per_delivery=val["energy_per_delivery"],
                                   val_wasted_trips=val["wasted_trips"], val_fairness=val["fairness"])
                        # Cooperative runs keep the team with the best held-out fleet
                        # score.  Competitive and mixed runs keep wherever the robots'
                        # own incentives finally lead them -- picking by fleet score
                        # would hide exactly the effect those runs exist to show.
                        if cfg.mode != "cooperative":
                            if last:
                                self.best_score, self.best_team, self.best_generation = val["fleet_score"], team, generation
                                self.save()
                        elif val["fleet_score"] > self.best_score:
                            self.best_score, self.best_team, self.best_generation = val["fleet_score"], team, generation
                            self.save()
                        if self.verbose:
                            print(f"gen {generation:4d} | train {scores.mean():7.1f} (best {scores.max():7.1f}) | "
                                  f"val {val['fleet_score']:7.1f}  delivered {val['delivered']:5.1f}  "
                                  f"on-time {val['on_time_rate']:.0%} | critic {loss:6.3f} | "
                                  f"{time.time() - start:5.0f}s", flush=True)
                    self.history.append(row)
                    if writer is not None:
                        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})
                        handle.flush()
            except KeyboardInterrupt:
                print("Interrupted - keeping the best team found so far.")
            finally:
                if handle is not None:
                    handle.close()
        return dict(best_score=self.best_score, best_generation=self.best_generation, episodes=self.episodes,
                    seconds=time.time() - start)

    def save(self) -> None:
        if self.model_path is None or self.best_team is None:
            return
        meta = dict(method=self.cfg.method, mode=self.cfg.mode, protocol=self.sim.protocol,
                    team_weight=self.sim.team_weight, validation_score=self.best_score,
                    generation=self.best_generation, episodes=self.episodes, species=len(self.best_team),
                    train=asdict(self.cfg), sim=asdict(self.sim), floor=asdict(self.floor))
        save_team(self.model_path, self.best_team, self.spec, meta)
