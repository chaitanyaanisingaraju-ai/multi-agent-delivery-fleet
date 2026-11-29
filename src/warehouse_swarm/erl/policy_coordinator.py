"""Coordinator that drives robots with a trained ERL policy.

The Pygame renderer calls ``simulation.step()`` with no arguments and reads the
same state dictionaries it always has, so plugging a learned policy into the
demonstration needs no renderer changes at all: this subclass simply answers
that argument-less ``step`` with policy actions instead of A* actions.

The rule-based layers are untouched.  Battery accounting, station reservation
and queueing, dynamic-obstacle replanning and the simultaneous conflict resolver
all still run, and they still override the policy for a robot that is charging
or travelling to a station.  The policy governs task navigation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import SimulationConfig
from ..multi_robot.coordinator import MultiRobotStepResult
from .fast_coordinator import FastPlanningCoordinator
from .observation import ObservationBuilder
from .policy import QNetwork


class PolicyDrivenCoordinator(FastPlanningCoordinator):
    """Fast coordinator whose default actions come from a learned Q-network."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        robot_count: int = 10,
        max_steps: int | None = None,
        *,
        policy: QNetwork | str | Path | None = None,
        exploration: float = 0.0,
        observation_steps: int | None = None,
        seed: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(config=config, robot_count=robot_count, max_steps=max_steps, **kwargs)
        self.policy = QNetwork.load(policy) if isinstance(policy, (str, Path)) else policy
        self.exploration = float(exploration)
        self.builder = ObservationBuilder(self, observation_steps or max_steps or 300)
        self._rng = np.random.default_rng(seed)
        self.last_observation: np.ndarray | None = None
        self.last_actions: np.ndarray | None = None

    @property
    def controller_name(self) -> str:
        """Label the renderer can show in its sidebar."""
        return "ERL policy" if self.policy is not None else "A* baseline"

    def load_policy(self, path: str | Path) -> QNetwork:
        """Load a trained network from a ``.npz`` archive."""
        self.policy = QNetwork.load(path)
        return self.policy

    def policy_actions(self) -> dict[int, int]:
        """Return one action per robot from the current policy."""
        if self.policy is None:
            return self.get_astar_actions()
        observation = self.builder.build()
        actions = self.policy.act_epsilon_greedy(observation, self.exploration, self._rng)
        self.last_observation = observation
        self.last_actions = actions
        return {index: int(action) for index, action in enumerate(actions)}

    def step(self, actions: dict[int, int] | Iterable[int] | None = None) -> MultiRobotStepResult:
        """Advance one step, defaulting to policy actions when none are supplied."""
        if actions is None:
            if self._static_blocked is None or not self._fields_ready:
                self.rebuild_fields()
            actions = self.policy_actions()
        return super().step(actions)

    # ``get_astar_actions`` is deliberately *not* overridden.  A distance field
    # gives the shortest path on the static map, but it cannot route a robot
    # around another robot the way a fresh A* search can, so a field-based
    # baseline deadlocks in corridors and would understate the classical
    # planner it is meant to represent.  With no policy loaded this coordinator
    # therefore falls back to the project's original A* controller, unchanged.
