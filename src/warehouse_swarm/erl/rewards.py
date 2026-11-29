"""Energy-aware reward for multi-robot warehouse navigation.

Progress is measured with the breadth-first route distance rather than straight
-line distance, so a robot that walks the long way round a shelf rack is
credited for real progress instead of being punished for moving away from the
goal in Euclidean terms.  Energy appears twice: as a small per-unit charge on
every movement, and as a one-off penalty when a robot first drops into the
emergency band, which is the behaviour the project is trying to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ERLRewardConfig:
    """Weights for the per-robot reward terms."""

    progress_scale: float = 1.0
    step_penalty: float = -0.02
    stay_penalty: float = -0.05
    invalid_action_penalty: float = -0.25
    conflict_penalty: float = -0.15
    goal_reward: float = 25.0
    energy_scale: float = -0.02
    emergency_penalty: float = -2.0
    unreachable_penalty: float = -0.1
    terminal_distance_scale: float = -0.25
    completion_bonus: float = 20.0
    time_penalty: float = -0.01


@dataclass
class RewardBreakdown:
    """Accumulated reward components for one episode, for reporting."""

    progress: float = 0.0
    step: float = 0.0
    stay: float = 0.0
    invalid: float = 0.0
    conflict: float = 0.0
    goal: float = 0.0
    energy: float = 0.0
    emergency: float = 0.0
    unreachable: float = 0.0
    terminal: float = 0.0
    completion: float = 0.0
    time: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "progress": self.progress,
            "step": self.step,
            "stay": self.stay,
            "invalid": self.invalid,
            "conflict": self.conflict,
            "goal": self.goal,
            "energy": self.energy,
            "emergency": self.emergency,
            "unreachable": self.unreachable,
            "terminal": self.terminal,
            "completion": self.completion,
            "time": self.time,
            "total": self.total,
        }

    @property
    def total(self) -> float:
        return (
            self.progress
            + self.step
            + self.stay
            + self.invalid
            + self.conflict
            + self.goal
            + self.energy
            + self.emergency
            + self.unreachable
            + self.terminal
            + self.completion
            + self.time
        )


@dataclass
class StepSignals:
    """Per-robot facts about one committed simulation step."""

    previous_distance: np.ndarray
    current_distance: np.ndarray
    actions: np.ndarray
    invalid: np.ndarray
    blocked: np.ndarray
    reached_goal: np.ndarray
    already_completed: np.ndarray
    energy_used: np.ndarray
    entered_emergency: np.ndarray
    unreachable: np.ndarray = field(default=None)  # type: ignore[assignment]


ACTION_STAY = 0
LARGE_DISTANCE = 1e6


def step_rewards(
    signals: StepSignals,
    config: ERLRewardConfig,
    breakdown: RewardBreakdown | None = None,
) -> np.ndarray:
    """Return the per-robot reward vector for one committed step."""
    previous = np.where(np.isfinite(signals.previous_distance), signals.previous_distance, LARGE_DISTANCE)
    current = np.where(np.isfinite(signals.current_distance), signals.current_distance, LARGE_DISTANCE)
    active = ~signals.already_completed

    delta = previous - current
    # A distance that flips to or from "unreachable" would otherwise produce an
    # enormous spurious progress term; clamp it to a single step's worth.
    delta = np.clip(delta, -1.0, 1.0)
    progress = config.progress_scale * delta * active

    step = config.step_penalty * active
    stay = config.stay_penalty * ((signals.actions == ACTION_STAY) & active)
    invalid = config.invalid_action_penalty * (signals.invalid & active)
    conflict = config.conflict_penalty * (signals.blocked & active)
    goal = config.goal_reward * signals.reached_goal
    energy = config.energy_scale * signals.energy_used
    emergency = config.emergency_penalty * signals.entered_emergency
    unreachable = np.zeros_like(progress)
    if signals.unreachable is not None:
        unreachable = config.unreachable_penalty * (signals.unreachable & active)

    if breakdown is not None:
        breakdown.progress += float(progress.sum())
        breakdown.step += float(step.sum())
        breakdown.stay += float(stay.sum())
        breakdown.invalid += float(invalid.sum())
        breakdown.conflict += float(conflict.sum())
        breakdown.goal += float(goal.sum())
        breakdown.energy += float(energy.sum())
        breakdown.emergency += float(emergency.sum())
        breakdown.unreachable += float(unreachable.sum())

    total = progress + step + stay + invalid + conflict + goal + energy + emergency + unreachable
    return total.astype(np.float32)


def terminal_rewards(
    remaining_distance: np.ndarray,
    completed: np.ndarray,
    config: ERLRewardConfig,
    breakdown: RewardBreakdown | None = None,
) -> np.ndarray:
    """Return the end-of-episode reward for robots that never finished."""
    distance = np.where(np.isfinite(remaining_distance), remaining_distance, LARGE_DISTANCE)
    distance = np.minimum(distance, 200.0)
    terminal = config.terminal_distance_scale * distance * (~completed)
    if breakdown is not None:
        breakdown.terminal += float(terminal.sum())
    return terminal.astype(np.float32)


def episode_fitness(
    total_reward: float,
    robot_count: int,
    completion_rate: float,
    steps_used: int,
    config: ERLRewardConfig,
    breakdown: RewardBreakdown | None = None,
) -> float:
    """Collapse an episode into the single scalar the genetic algorithm ranks.

    Fitness is the mean per-robot return plus an explicit completion bonus and a
    small penalty on the number of steps taken, so two policies that both finish
    every task are separated by how quickly they did it.
    """
    completion = config.completion_bonus * completion_rate
    time_penalty = config.time_penalty * steps_used
    if breakdown is not None:
        # Assigned, not accumulated: fitness may be queried more than once per
        # episode and these two terms describe the episode as a whole.
        breakdown.completion = completion
        breakdown.time = time_penalty
    mean_return = total_reward / max(1, robot_count)
    return float(mean_return + completion + time_penalty)
