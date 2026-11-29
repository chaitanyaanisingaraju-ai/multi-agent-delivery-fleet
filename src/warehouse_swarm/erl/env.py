"""Multi-robot training environment for evolutionary reinforcement learning.

The environment is a thin, vectorised shell around
:class:`~warehouse_swarm.erl.fast_coordinator.FastPlanningCoordinator`.  All of
the simulation rules -- simultaneous movement, conflict rejection, battery
drain, station reservation and queueing, dynamic obstacles -- stay inside the
coordinator, so a policy trained here is trained against the same mechanics that
the Pygame demonstration runs.

``step`` takes one action per robot and returns per-robot observations, rewards
and a mask of which robots were actually under policy control.  Robots that the
rule-based charging layer has taken over are masked out, so their transitions
never contaminate the replay buffer with actions the policy did not choose.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..config import SimulationConfig, load_config
from .fast_coordinator import FastPlanningCoordinator
from .observation import OBSERVATION_SIZE, ObservationBuilder
from .rewards import (
    ERLRewardConfig,
    RewardBreakdown,
    StepSignals,
    episode_fitness,
    step_rewards,
    terminal_rewards,
)

ACTION_COUNT = 5

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default_config.yaml"


@dataclass
class ERLEnvConfig:
    """Everything that defines one training scenario."""

    robot_count: int = 10
    max_episode_steps: int = 300
    initial_battery: float = 80.0
    dynamic_obstacles: bool = False
    config_path: str | Path | None = None
    reward: ERLRewardConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.robot_count <= 0:
            raise ValueError("robot_count must be positive")
        if self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        if self.reward is None:
            self.reward = ERLRewardConfig()

    def simulation_config(self) -> SimulationConfig:
        """Build the typed simulation config this scenario runs on."""
        path = self.config_path or DEFAULT_CONFIG_PATH
        base = load_config(path)
        return replace(
            base,
            robot_count=self.robot_count,
            initial_battery=self.initial_battery,
            max_steps=self.max_episode_steps,
            dynamic_obstacles_enabled=self.dynamic_obstacles,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_count": self.robot_count,
            "max_episode_steps": self.max_episode_steps,
            "initial_battery": self.initial_battery,
            "dynamic_obstacles": self.dynamic_obstacles,
            "config_path": str(self.config_path) if self.config_path else None,
        }


class MultiRobotERLEnv:
    """Vectorised multi-robot environment with a shared per-robot observation."""

    observation_size = OBSERVATION_SIZE
    action_count = ACTION_COUNT

    def __init__(self, config: ERLEnvConfig | None = None) -> None:
        self.config = config or ERLEnvConfig()
        self.simulation_config = self.config.simulation_config()
        self.coordinator = FastPlanningCoordinator(
            config=self.simulation_config,
            robot_count=self.config.robot_count,
            max_steps=self.config.max_episode_steps,
            dynamic_obstacles_enabled=self.config.dynamic_obstacles,
        )
        self.builder = ObservationBuilder(self.coordinator, self.config.max_episode_steps)
        self.robot_count = self.config.robot_count
        self.breakdown = RewardBreakdown()
        self.step_count = 0
        self.done = True
        self._previous_distance = np.zeros(self.robot_count, dtype=np.float64)
        self._previous_energy = np.zeros(self.robot_count, dtype=np.float64)
        self._previous_emergency = np.zeros(self.robot_count, dtype=bool)
        self._previous_completed = np.zeros(self.robot_count, dtype=bool)
        self._episode_reward = 0.0

    # ------------------------------------------------------------------ core

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Reset the warehouse and return the initial ``(robots, 30)`` observation."""
        self.coordinator.reset(seed=seed)
        self.step_count = 0
        self.done = False
        self.breakdown = RewardBreakdown()
        self._episode_reward = 0.0
        self._previous_distance = self._route_distances()
        self._previous_energy = np.asarray(
            [state.energy_consumed for state in self.coordinator.states], dtype=np.float64
        )
        self._previous_emergency = np.asarray(
            [state.emergency_battery for state in self.coordinator.states], dtype=bool
        )
        self._previous_completed = np.zeros(self.robot_count, dtype=bool)
        return self.builder.build()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        """Commit one simultaneous action per robot.

        Returns the next observation, the per-robot reward vector, whether the
        episode finished, and an info dictionary that carries the policy-control
        mask used when storing transitions.
        """
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset() first")
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        if actions.shape[0] != self.robot_count:
            raise ValueError(f"Expected {self.robot_count} actions, received {actions.shape[0]}")
        if np.any(actions < 0) or np.any(actions >= ACTION_COUNT):
            raise ValueError(f"Actions must lie in [0, {ACTION_COUNT - 1}]")

        invalid_before = np.asarray(
            [state.invalid_movements for state in self.coordinator.states], dtype=np.int64
        )
        blocked_before = np.asarray(
            [state.blocked_movements for state in self.coordinator.states], dtype=np.int64
        )
        completed_before = np.asarray([state.completed for state in self.coordinator.states], dtype=bool)

        result = self.coordinator.step({index: int(action) for index, action in enumerate(actions)})
        self.step_count += 1
        # Ask the coordinator which actions it actually executed.  The charging
        # layer can claim a robot part-way through a step, so this has to be
        # read afterwards rather than predicted beforehand.
        controlled = self.coordinator.policy_controlled_mask(completed_before)

        states = self.coordinator.states
        invalid_after = np.asarray([state.invalid_movements for state in states], dtype=np.int64)
        blocked_after = np.asarray([state.blocked_movements for state in states], dtype=np.int64)
        completed_after = np.asarray([state.completed for state in states], dtype=bool)
        energy_after = np.asarray([state.energy_consumed for state in states], dtype=np.float64)
        emergency_after = np.asarray([state.emergency_battery for state in states], dtype=bool)
        current_distance = self._route_distances()

        signals = StepSignals(
            previous_distance=self._previous_distance,
            current_distance=current_distance,
            actions=actions,
            invalid=(invalid_after > invalid_before),
            blocked=(blocked_after > blocked_before),
            reached_goal=(completed_after & ~completed_before),
            already_completed=completed_before,
            energy_used=np.maximum(0.0, energy_after - self._previous_energy),
            entered_emergency=(emergency_after & ~self._previous_emergency),
            unreachable=~np.isfinite(current_distance),
        )
        rewards = step_rewards(signals, self.config.reward, self.breakdown)

        self._previous_distance = current_distance
        self._previous_energy = energy_after
        self._previous_emergency = emergency_after
        self._previous_completed = completed_after

        truncated = self.step_count >= self.config.max_episode_steps
        terminated = bool(result.all_goals_completed)
        self.done = terminated or truncated or self.coordinator.ended

        self._episode_reward += float(rewards.sum())
        if self.done:
            # End-of-episode shaping scores how far each unfinished robot still
            # had to go.  It belongs to the episode, not to the final action, so
            # it counts towards fitness but is deliberately kept out of the
            # rewards handed to the learner -- attributing a penalty of up to
            # -50 to one arbitrary last move would wreck the value estimates.
            self._episode_reward += float(
                terminal_rewards(current_distance, completed_after, self.config.reward, self.breakdown).sum()
            )

        info = {
            "policy_controlled": controlled,
            "completed": completed_after,
            "terminated": terminated,
            "truncated": truncated,
            "step": self.step_count,
        }
        return self.builder.build(), rewards.astype(np.float32), self.done, info

    # --------------------------------------------------------------- reports

    def fitness(self) -> float:
        """Scalar episode score used to rank individuals in the population."""
        metrics = self.coordinator.get_metrics()
        return episode_fitness(
            self._episode_reward,
            self.robot_count,
            float(metrics["completion_rate"]),
            self.step_count,
            self.config.reward,
            self.breakdown,
        )

    def episode_metrics(self) -> dict[str, Any]:
        """Simulation metrics plus the reward decomposition for this episode."""
        metrics = dict(self.coordinator.get_metrics())
        metrics["episode_reward"] = self._episode_reward
        metrics["episode_steps"] = self.step_count
        metrics["fitness"] = self.fitness()
        metrics["reward_breakdown"] = self.breakdown.as_dict()
        return metrics

    def _route_distances(self) -> np.ndarray:
        fields = self.coordinator.fields
        return np.asarray(
            [fields.distance(state.goal, state.position) for state in self.coordinator.states],
            dtype=np.float64,
        )
