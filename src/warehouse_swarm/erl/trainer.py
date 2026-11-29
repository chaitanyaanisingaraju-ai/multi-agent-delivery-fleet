"""The Evolutionary Reinforcement Learning training loop.

One generation does four things:

1. every individual in the population plays the *same* episode, in parallel;
2. every transition from those episodes is written to a shared replay buffer;
3. a Double DQN learner takes gradient steps on that buffer;
4. selection, crossover and mutation produce the next population, and the
   learner's own network is periodically injected into it.

Steps 1 and 4 alone are plain neuroevolution (``mode="ea"``).  Steps 2, 3 and
the injection are what make it ERL: the evolutionary search supplies diverse
exploration and a fitness signal that tolerates sparse rewards, while the
gradient learner extracts far more from each collected step than mutation ever
could.  Injection is the only channel between them, and it is one-way by
selection: an injected policy that is not competitive is simply bred out.
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .env import ACTION_COUNT, ERLEnvConfig
from .learner import DoubleDQNLearner, LearnerConfig
from .observation import OBSERVATION_SIZE
from .policy import QNetwork
from .population import EvolutionConfig, evolve_population, initial_population
from .replay import ReplayBuffer
from .rollout import RolloutResult, evaluate_population

TRAINING_MODES = ("erl", "ea")


@dataclass
class TrainingConfig:
    """Everything that defines a training run."""

    mode: str = "erl"
    generations: int = 150
    seed: int = 7
    episode_seed_start: int = 1000
    hidden_sizes: tuple[int, ...] = (64, 64)
    workers: int = 0
    buffer_capacity: int = 400_000
    injection_period: int = 1
    validate_every: int = 10
    validation_seeds: tuple[int, ...] = (91, 92, 93)
    checkpoint_every: int = 10
    output_dir: Path = Path("results")
    model_path: Path = Path("models/warehouse_erl")
    log_name: str = "erl_training_log.csv"
    env: ERLEnvConfig = field(default_factory=ERLEnvConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)

    def __post_init__(self) -> None:
        if self.mode not in TRAINING_MODES:
            raise ValueError(f"mode must be one of {TRAINING_MODES}, received {self.mode!r}")
        if self.generations <= 0:
            raise ValueError("generations must be positive")
        self.output_dir = Path(self.output_dir)
        self.model_path = Path(self.model_path)

    @property
    def uses_learner(self) -> bool:
        return self.mode == "erl"

    def resolved_workers(self) -> int:
        """Number of worker processes to use, ``1`` meaning run in-process."""
        if self.workers > 0:
            return int(self.workers)
        available = mp.cpu_count() or 1
        # Leave a core for the operating system and cap at the population size:
        # more workers than individuals would just idle.
        return max(1, min(available - 1, self.evolution.population_size))

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "generations": self.generations,
            "seed": self.seed,
            "hidden_sizes": list(self.hidden_sizes),
            "workers": self.resolved_workers(),
            "environment": self.env.to_dict(),
            "evolution": asdict(self.evolution),
            "learner": asdict(self.learner) if self.uses_learner else None,
        }


@dataclass
class GenerationReport:
    """One row of the training log."""

    generation: int
    episode_seed: int
    best_fitness: float
    mean_fitness: float
    worst_fitness: float
    best_completion: float
    mean_completion: float
    mean_steps: float
    mean_energy: float
    mean_conflicts: float
    mean_invalid: float
    learner_fitness: float
    learner_completion: float
    learner_loss: float
    learner_mean_q: float
    buffer_size: int
    injected: bool
    champion_score: float
    elapsed_seconds: float

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


class ERLTrainer:
    """Run Evolutionary Reinforcement Learning over the warehouse environment."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.rng = np.random.default_rng(self.config.seed)
        template = QNetwork(
            OBSERVATION_SIZE,
            ACTION_COUNT,
            self.config.hidden_sizes,
            rng=self.rng,
        )
        self.parameter_count = template.parameter_count
        self.population = initial_population(
            lambda: QNetwork(
                OBSERVATION_SIZE, ACTION_COUNT, self.config.hidden_sizes, rng=self.rng
            ).get_flat(),
            self.config.evolution,
            self.rng,
        )
        self.buffer = ReplayBuffer(self.config.buffer_capacity, OBSERVATION_SIZE)
        self.learner: DoubleDQNLearner | None = None
        if self.config.uses_learner:
            self.learner = DoubleDQNLearner(
                template.clone(), self.buffer, self.config.learner, np.random.default_rng(self.config.seed + 1)
            )
        self.champion: np.ndarray = self.population[0].copy()
        self.champion_score = -float("inf")
        self.reports: list[GenerationReport] = []
        self._started_at = 0.0

    # ------------------------------------------------------------------- run

    def train(self, progress: bool = True) -> dict[str, Any]:
        """Run the configured number of generations and return a run summary."""
        config = self.config
        config.output_dir.mkdir(parents=True, exist_ok=True)
        config.model_path.parent.mkdir(parents=True, exist_ok=True)
        workers = config.resolved_workers()
        self._started_at = time.perf_counter()
        pool = None
        interrupted = False
        try:
            if workers > 1:
                # "spawn" is the only start method Windows offers, so using it
                # everywhere means this code path is the one that gets tested.
                pool = mp.get_context("spawn").Pool(processes=workers)
            for generation in range(config.generations):
                self._run_generation(generation, pool, progress)
        except KeyboardInterrupt:
            interrupted = True
            if progress:
                print("\nInterrupted; saving the best policy found so far.")
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
        summary = self._finalise(interrupted)
        if progress:
            self._print_summary(summary)
        return summary

    def _run_generation(self, generation: int, pool, progress: bool) -> None:
        config = self.config
        started = time.perf_counter()
        episode_seed = config.episode_seed_start + generation

        population_to_run = list(self.population)
        learner_index = -1
        exploration = 0.0
        if self.learner is not None:
            # The learner plays its own exploratory episode each generation.
            # Evolution's rollouts are greedy, so without this the buffer would
            # only ever see behaviour the population already produces.
            learner_index = len(population_to_run)
            population_to_run.append(self.learner.actor_parameters())
            exploration = config.learner.exploration(generation)

        results = evaluate_population(
            population_to_run,
            config.env,
            episode_seed,
            hidden_sizes=config.hidden_sizes,
            epsilon=0.0,
            # Pure neuroevolution never reads the buffer, so there is no reason
            # to pay for collecting and shipping transitions between processes.
            collect_transitions=self.learner is not None,
            pool=pool,
            action_seed=int(self.rng.integers(0, 2**31 - 1)),
        )
        if learner_index >= 0:
            # Re-run just the learner's actor with exploration enabled.
            learner_results = evaluate_population(
                [self.learner.actor_parameters()],
                config.env,
                episode_seed,
                hidden_sizes=config.hidden_sizes,
                epsilon=exploration,
                collect_transitions=True,
                pool=None,
                action_seed=int(self.rng.integers(0, 2**31 - 1)),
            )
            results.append(learner_results[0])

        for result in results:
            transitions = result.transitions()
            if transitions is not None:
                self.buffer.add_batch(*transitions)

        population_results = results[: config.evolution.population_size]
        fitnesses = np.asarray([result.fitness for result in population_results], dtype=np.float64)

        learner_result: RolloutResult | None = None
        if learner_index >= 0:
            learner_result = results[learner_index]

        loss = float("nan")
        if self.learner is not None:
            loss = self.learner.train()

        injected = False
        if self.learner is not None and config.injection_period > 0:
            if (generation + 1) % config.injection_period == 0:
                weakest = int(np.argmin(fitnesses))
                self.population[weakest] = self.learner.actor_parameters()
                fitnesses[weakest] = learner_result.fitness if learner_result else fitnesses[weakest]
                injected = True

        champion_score = self._update_champion(generation, fitnesses, learner_result)

        report = GenerationReport(
            generation=generation,
            episode_seed=episode_seed,
            best_fitness=float(np.max(fitnesses)),
            mean_fitness=float(np.mean(fitnesses)),
            worst_fitness=float(np.min(fitnesses)),
            best_completion=float(population_results[int(np.argmax(fitnesses))].completion_rate),
            mean_completion=float(np.mean([result.completion_rate for result in population_results])),
            mean_steps=float(np.mean([result.metrics.get("episode_steps", 0) for result in population_results])),
            mean_energy=float(
                np.mean([result.metrics.get("total_energy_consumed", 0.0) for result in population_results])
            ),
            mean_conflicts=float(
                np.mean([result.metrics.get("total_conflicts", 0) for result in population_results])
            ),
            mean_invalid=float(
                np.mean([result.metrics.get("total_invalid_movements", 0) for result in population_results])
            ),
            learner_fitness=float(learner_result.fitness) if learner_result else float("nan"),
            learner_completion=float(learner_result.completion_rate) if learner_result else float("nan"),
            learner_loss=loss,
            learner_mean_q=self.learner.last_mean_q if self.learner else float("nan"),
            buffer_size=len(self.buffer),
            injected=injected,
            champion_score=champion_score,
            elapsed_seconds=time.perf_counter() - started,
        )
        self.reports.append(report)
        if progress:
            self._print_generation(report)

        self.population, _ = evolve_population(self.population, fitnesses, config.evolution, self.rng)

        if config.checkpoint_every > 0 and (generation + 1) % config.checkpoint_every == 0:
            self._write_log()
            self._save_champion(generation)

    # -------------------------------------------------------------- champion

    def _update_champion(
        self,
        generation: int,
        fitnesses: np.ndarray,
        learner_result: RolloutResult | None,
        force: bool = False,
    ) -> float:
        """Promote the generation's best policy if it validates well.

        Fitness on a single episode is noisy -- one unlucky traffic jam can cost
        a good policy an entire episode -- so a candidate is only crowned after
        it has been re-run on a fixed set of held-out seeds it never trained on.
        Between validations the champion simply keeps its previous score.
        """
        config = self.config
        due = config.validate_every > 0 and (generation + 1) % config.validate_every == 0
        last_generation = generation >= config.generations - 1
        if not (due or last_generation or force):
            return self.champion_score

        candidates = []
        if fitnesses.size:
            candidates.append(self.population[int(np.argmax(fitnesses))])
        if learner_result is not None and self.learner is not None:
            candidates.append(self.learner.actor_parameters())
        if self.champion_score > -float("inf"):
            candidates.append(self.champion)
        if not candidates:
            candidates.append(self.champion)

        best_score = self.champion_score
        best_genome = self.champion
        for genome in candidates:
            score = float(
                np.mean(
                    [
                        result.fitness
                        for seed in config.validation_seeds
                        for result in evaluate_population(
                            [genome],
                            config.env,
                            seed,
                            hidden_sizes=config.hidden_sizes,
                            collect_transitions=False,
                            pool=None,
                        )
                    ]
                )
            )
            if score > best_score:
                best_score = score
                best_genome = genome
        self.champion = np.asarray(best_genome, dtype=np.float32).copy()
        self.champion_score = best_score
        return best_score

    # --------------------------------------------------------------- outputs

    def champion_network(self) -> QNetwork:
        """Return the best validated policy as a usable network."""
        return QNetwork(
            OBSERVATION_SIZE,
            ACTION_COUNT,
            self.config.hidden_sizes,
            parameters=self.champion,
        )

    def _save_champion(self, generation: int) -> Path:
        metadata = {
            "algorithm": "ERL" if self.config.uses_learner else "EA",
            "generation": generation + 1,
            "champion_score": self.champion_score,
            "parameters": int(self.parameter_count),
            **self.config.summary(),
        }
        path = self.champion_network().save(self.config.model_path, metadata)
        with self.config.model_path.with_suffix(".json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, default=str)
        return path

    def _write_log(self) -> Path:
        path = self.config.output_dir / self.config.log_name
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [report.as_row() for report in self.reports]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(GenerationReport.__dataclass_fields__.keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _finalise(self, interrupted: bool) -> dict[str, Any]:
        generations_run = len(self.reports)
        if generations_run and self.champion_score == -float("inf"):
            # Training stopped before the first scheduled validation, so no
            # policy has been scored yet; validate the current elite now rather
            # than saving an untested genome.
            self._update_champion(generations_run - 1, np.asarray([0.0]), None, force=True)
        log_path = self._write_log()
        model_path = self._save_champion(max(0, generations_run - 1))
        return {
            "mode": self.config.mode,
            "generations_requested": self.config.generations,
            "generations_completed": generations_run,
            "interrupted": interrupted,
            "champion_score": self.champion_score,
            "parameters": int(self.parameter_count),
            "model_path": str(model_path),
            "log_path": str(log_path),
            "buffer_size": len(self.buffer),
            "total_seconds": time.perf_counter() - self._started_at,
            "workers": self.config.resolved_workers(),
        }

    # -------------------------------------------------------------- printing

    def _print_generation(self, report: GenerationReport) -> None:
        remaining = self.config.generations - report.generation - 1
        elapsed_total = time.perf_counter() - self._started_at
        average = elapsed_total / max(1, report.generation + 1)
        eta = remaining * average
        learner = ""
        if self.config.uses_learner:
            learner = f" | learner {report.learner_fitness:8.2f} loss {report.learner_loss:7.4f}"
        print(
            f"gen {report.generation + 1:4d}/{self.config.generations} "
            f"| best {report.best_fitness:8.2f} mean {report.mean_fitness:8.2f} "
            f"| done {report.best_completion:5.1%} "
            f"| steps {report.mean_steps:5.0f} energy {report.mean_energy:6.0f} "
            f"| buffer {report.buffer_size:7d}{learner}"
            f"{' | injected' if report.injected else ''}"
            f" | {report.elapsed_seconds:5.1f}s ETA {eta / 60:5.1f}m",
            flush=True,
        )

    @staticmethod
    def _print_summary(summary: dict[str, Any]) -> None:
        print("\n--- training complete ---")
        for key in (
            "mode",
            "generations_completed",
            "champion_score",
            "parameters",
            "workers",
            "buffer_size",
            "model_path",
            "log_path",
        ):
            print(f"{key:>22}: {summary[key]}")
        print(f"{'total_minutes':>22}: {summary['total_seconds'] / 60:.1f}")
