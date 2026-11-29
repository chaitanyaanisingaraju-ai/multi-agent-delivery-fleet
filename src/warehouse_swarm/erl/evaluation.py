"""Headless comparison of the ERL policy against the classical baselines.

Every controller is run on the *same* episode seeds with the same warehouse,
robot count and battery budget, so the resulting table is a like-for-like
comparison rather than three separate experiments.  Alongside completion rate
the report carries the energy figures the project is actually about: energy
consumed per completed task, charging sessions, emergency events, and how many
robots ended up stranded without a reachable station.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..config import SimulationConfig
from ..multi_robot.dynamic_coordinator import DynamicObstacleCoordinator
from .env import ERLEnvConfig
from .policy import QNetwork
from .policy_coordinator import PolicyDrivenCoordinator

CONTROLLERS = ("erl", "astar", "random", "greedy")


@dataclass
class EpisodeRecord:
    """One controller's result on one episode."""

    controller: str
    robots: int
    seed: int
    steps: int
    completion_rate: float
    completed_robots: int
    total_distance: float
    conflicts: int
    blocked_movements: int
    invalid_movements: int
    energy_consumed: float
    energy_charged: float
    charging_sessions: int
    emergency_events: int
    stranded_robots: int
    minimum_battery: float
    average_battery: float
    energy_per_completed_task: float
    elapsed_seconds: float


@dataclass
class ControllerSummary:
    """Aggregate of one controller over a set of episodes."""

    controller: str
    robots: int
    episodes: int
    mean_completion_rate: float
    mean_steps: float
    mean_energy_consumed: float
    mean_energy_per_completed_task: float
    mean_conflicts: float
    mean_invalid_movements: float
    mean_charging_sessions: float
    mean_emergency_events: float
    mean_stranded_robots: float
    mean_minimum_battery: float
    full_completion_episodes: int
    mean_elapsed_seconds: float

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


def _build_simulation(
    controller: str,
    simulation_config: SimulationConfig,
    robots: int,
    max_steps: int,
    policy: QNetwork | None,
    seed: int,
):
    """Create a coordinator wired for the requested controller.

    The A* baseline deliberately runs on the project's own unmodified
    coordinator rather than the ERL package's faster subclass.  The two are
    tested to behave identically, but a baseline should not have to inherit
    anything from the method it is being compared against.
    """
    if controller == "astar":
        return DynamicObstacleCoordinator(
            config=simulation_config, robot_count=robots, max_steps=max_steps
        )
    return PolicyDrivenCoordinator(
        config=simulation_config,
        robot_count=robots,
        max_steps=max_steps,
        policy=policy if controller == "erl" else None,
        observation_steps=max_steps,
        seed=seed,
    )


def _actions_for(controller: str, simulation: PolicyDrivenCoordinator, rng: np.random.Generator):
    if controller == "random":
        return {robot_id: int(rng.integers(5)) for robot_id in range(simulation.robot_count)}
    if controller == "greedy":
        # Follow the static distance field with no awareness of other robots:
        # the simplest possible planner, included to show what the conflict
        # resolver alone can and cannot rescue.
        actions = {}
        for state in simulation.states:
            target = simulation.fields.descend(state.goal, state.position)
            delta = (0, 0) if target is None else (target[0] - state.position[0], target[1] - state.position[1])
            mapping = {(0, 0): 0, (0, -1): 1, (0, 1): 2, (-1, 0): 3, (1, 0): 4}
            actions[state.robot_id] = mapping.get(delta, 0)
        return actions
    # "erl" and "astar" both let the coordinator supply its own default action.
    return None


def evaluate_controller(
    controller: str,
    env_config: ERLEnvConfig,
    seeds: Sequence[int],
    policy: QNetwork | None = None,
    robots: int | None = None,
) -> tuple[ControllerSummary, list[EpisodeRecord]]:
    """Run one controller over ``seeds`` and return its summary and episodes."""
    if controller not in CONTROLLERS:
        raise ValueError(f"controller must be one of {CONTROLLERS}, received {controller!r}")
    if controller == "erl" and policy is None:
        raise ValueError("The erl controller requires a trained policy")
    robot_count = robots or env_config.robot_count
    simulation_config = env_config.simulation_config()
    max_steps = env_config.max_episode_steps

    records: list[EpisodeRecord] = []
    for seed in seeds:
        simulation = _build_simulation(controller, simulation_config, robot_count, max_steps, policy, seed)
        simulation.reset(seed=seed)
        rng = np.random.default_rng(seed)
        started = time.perf_counter()
        steps = 0
        for _ in range(max_steps):
            if simulation.ended:
                break
            result = simulation.step(_actions_for(controller, simulation, rng))
            steps += 1
            if result.all_goals_completed:
                break
        elapsed = time.perf_counter() - started
        metrics = simulation.get_metrics()
        completed = int(metrics["completed_robots"])
        energy = float(metrics["total_energy_consumed"])
        records.append(
            EpisodeRecord(
                controller=controller,
                robots=robot_count,
                seed=int(seed),
                steps=steps,
                completion_rate=float(metrics["completion_rate"]),
                completed_robots=completed,
                total_distance=float(metrics["total_distance"]),
                conflicts=int(metrics["total_conflicts"]),
                blocked_movements=int(metrics["total_blocked_movements"]),
                invalid_movements=int(metrics["total_invalid_movements"]),
                energy_consumed=energy,
                energy_charged=float(metrics["total_energy_charged"]),
                charging_sessions=int(metrics["completed_charging_sessions"]),
                emergency_events=int(metrics["emergency_events"]),
                stranded_robots=int(metrics["robots_unable_to_reach_station"]),
                minimum_battery=float(metrics["minimum_battery"]),
                average_battery=float(metrics["average_battery"]),
                energy_per_completed_task=energy / completed if completed else float("nan"),
                elapsed_seconds=elapsed,
            )
        )

    summary = ControllerSummary(
        controller=controller,
        robots=robot_count,
        episodes=len(records),
        mean_completion_rate=float(np.mean([record.completion_rate for record in records])),
        mean_steps=float(np.mean([record.steps for record in records])),
        mean_energy_consumed=float(np.mean([record.energy_consumed for record in records])),
        mean_energy_per_completed_task=float(
            np.nanmean([record.energy_per_completed_task for record in records])
        ),
        mean_conflicts=float(np.mean([record.conflicts for record in records])),
        mean_invalid_movements=float(np.mean([record.invalid_movements for record in records])),
        mean_charging_sessions=float(np.mean([record.charging_sessions for record in records])),
        mean_emergency_events=float(np.mean([record.emergency_events for record in records])),
        mean_stranded_robots=float(np.mean([record.stranded_robots for record in records])),
        mean_minimum_battery=float(np.mean([record.minimum_battery for record in records])),
        full_completion_episodes=sum(record.completion_rate >= 1.0 for record in records),
        mean_elapsed_seconds=float(np.mean([record.elapsed_seconds for record in records])),
    )
    return summary, records


def compare_controllers(
    env_config: ERLEnvConfig,
    seeds: Sequence[int],
    policy: QNetwork | None = None,
    controllers: Iterable[str] = ("erl", "astar", "greedy", "random"),
    robot_counts: Sequence[int] | None = None,
) -> tuple[list[ControllerSummary], list[EpisodeRecord]]:
    """Compare several controllers across one or more robot counts."""
    summaries: list[ControllerSummary] = []
    records: list[EpisodeRecord] = []
    for robots in robot_counts or (env_config.robot_count,):
        for controller in controllers:
            if controller == "erl" and policy is None:
                continue
            summary, episode_records = evaluate_controller(controller, env_config, seeds, policy, robots)
            summaries.append(summary)
            records.extend(episode_records)
    return summaries, records


def save_records(records: Sequence[EpisodeRecord], path: str | Path) -> Path:
    """Write per-episode results to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(EpisodeRecord.__dataclass_fields__.keys()))
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)
    return target


def save_summaries(summaries: Sequence[ControllerSummary], path: str | Path) -> Path:
    """Write the aggregate comparison table to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ControllerSummary.__dataclass_fields__.keys()))
        writer.writeheader()
        writer.writerows(summary.as_row() for summary in summaries)
    return target


def format_table(summaries: Sequence[ControllerSummary]) -> str:
    """Render the comparison as a fixed-width table for the terminal."""
    header = (
        f"{'controller':<10} {'robots':>6} {'done':>7} {'steps':>7} {'energy':>8} "
        f"{'E/task':>8} {'conflicts':>9} {'invalid':>8} {'charges':>8} {'emerg':>6} {'stranded':>8}"
    )
    lines = [header, "-" * len(header)]
    for summary in summaries:
        lines.append(
            f"{summary.controller:<10} {summary.robots:>6} {summary.mean_completion_rate:>6.1%} "
            f"{summary.mean_steps:>7.1f} {summary.mean_energy_consumed:>8.1f} "
            f"{summary.mean_energy_per_completed_task:>8.2f} {summary.mean_conflicts:>9.1f} "
            f"{summary.mean_invalid_movements:>8.1f} {summary.mean_charging_sessions:>8.1f} "
            f"{summary.mean_emergency_events:>6.1f} {summary.mean_stranded_robots:>8.1f}"
        )
    return "\n".join(lines)
