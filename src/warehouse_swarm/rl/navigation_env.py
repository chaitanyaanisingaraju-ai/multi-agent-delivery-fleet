"""Gymnasium single-agent warehouse navigation environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import SimulationConfig, load_config
from ..environment import Warehouse
from ..planning import astar
from .observation import OBSERVATION_SIZE, build_observation
from .rewards import RewardConfig, calculate_reward


# Grid action mapping: y decreases up, y increases down.
ACTION_STAY = 0
ACTION_UP = 1
ACTION_DOWN = 2
ACTION_LEFT = 3
ACTION_RIGHT = 4
ACTION_DELTAS: dict[int, tuple[int, int]] = {
    ACTION_STAY: (0, 0),
    ACTION_UP: (0, -1),
    ACTION_DOWN: (0, 1),
    ACTION_LEFT: (-1, 0),
    ACTION_RIGHT: (1, 0),
}


class WarehouseNavigationEnv(gym.Env[np.ndarray, int]):
    """Single robot navigation task over the existing static warehouse map."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: str | Path | None = None,
        max_episode_steps: int = 200,
        render_mode: str | None = None,
        fixed_start: tuple[int, int] | None = None,
        fixed_goal: tuple[int, int] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        if render_mode not in (None,):
            raise ValueError("Only headless render_mode=None is currently supported")
        self.config: SimulationConfig = load_config(config_path or Path(__file__).parents[3] / "configs" / "default_config.yaml")
        self.max_episode_steps = int(max_episode_steps)
        self.render_mode = render_mode
        self.fixed_start = fixed_start
        self.fixed_goal = fixed_goal
        self.reward_config = RewardConfig()
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=np.full(OBSERVATION_SIZE, -1.0, dtype=np.float32),
            high=np.ones(OBSERVATION_SIZE, dtype=np.float32),
            dtype=np.float32,
        )
        self.warehouse: Warehouse | None = None
        self.robot = None
        self.goal: tuple[int, int] | None = None
        self.start: tuple[int, int] | None = None
        self.step_count = 0
        self.previous_distance = 0.0
        self.last_invalid_action = False
        self.last_collision = False
        self._terminated = False
        self._truncated = False
        if seed is not None:
            self.reset(seed=seed)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the warehouse and return an observation plus diagnostic info."""
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        self.warehouse = Warehouse(self.config)
        self.robot = self.warehouse.robots[0]
        requested_start = options.get("start", self.fixed_start) if options else self.fixed_start
        requested_goal = options.get("goal", self.fixed_goal) if options else self.fixed_goal
        self.start, self.goal = self._select_positions(requested_start, requested_goal)
        self.robot.reset(self.start)
        self.step_count = 0
        self.previous_distance = self._distance_to_goal()
        self.last_invalid_action = False
        self.last_collision = False
        self._terminated = False
        self._truncated = False
        observation = self._get_observation()
        return observation, self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one discrete move and return the Gymnasium transition tuple."""
        if self._terminated or self._truncated:
            raise RuntimeError("step() called after the episode ended; call reset() first")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}; expected an integer in [0, 4]")
        assert self.warehouse is not None and self.robot is not None and self.goal is not None
        delta = ACTION_DELTAS[int(action)]
        proposed = (self.robot.current_cell[0] + delta[0], self.robot.current_cell[1] + delta[1])
        self.last_invalid_action = not self._is_valid_position(proposed)
        if not self.last_invalid_action:
            self.robot.position = np.asarray(proposed, dtype=float)
            self.robot.path_history.append(tuple(self.robot.position))
        self.robot.velocity[:] = 0.0
        self.robot.collision = False
        self.last_collision = False
        self.step_count += 1
        current_distance = self._distance_to_goal()
        reached_goal = current_distance == 0.0
        reward, components = calculate_reward(
            self.previous_distance,
            current_distance,
            invalid_action=self.last_invalid_action,
            stayed=int(action) == ACTION_STAY,
            reached_goal=reached_goal,
            collision=self.last_collision,
            config=self.reward_config,
        )
        self.previous_distance = current_distance
        self._terminated = reached_goal or self.last_collision
        self._truncated = self.step_count >= self.max_episode_steps and not self._terminated
        info = self._info()
        info.update(components)
        info["invalid_action"] = self.last_invalid_action
        info["collision"] = self.last_collision
        return self._get_observation(), float(reward), self._terminated, self._truncated, info

    def render(self) -> None:
        """No-op headless renderer; the environment never opens a Pygame window."""
        return None

    def close(self) -> None:
        """Release environment resources (there are no GUI resources in this mode)."""
        return None

    def _get_observation(self) -> np.ndarray:
        assert self.warehouse is not None and self.robot is not None and self.goal is not None
        return build_observation(self.robot, self.goal, self.warehouse, self.step_count, self.max_episode_steps)

    def _info(self) -> dict[str, Any]:
        assert self.robot is not None and self.goal is not None and self.start is not None
        return {
            "robot_id": self.robot.robot_id,
            "start_position": self.start,
            "goal_position": self.goal,
            "step": self.step_count,
            "distance_to_goal": self._distance_to_goal(),
            "invalid_action": self.last_invalid_action,
            "collision": self.last_collision,
        }

    def _distance_to_goal(self) -> float:
        assert self.robot is not None and self.goal is not None
        return float(np.linalg.norm(np.asarray(self.goal, dtype=float) - self.robot.position))

    def _is_valid_position(self, position: tuple[int, int]) -> bool:
        assert self.warehouse is not None and self.robot is not None
        if not self.warehouse.in_bounds(position) or position in self.warehouse.blocked_cells:
            return False
        radius = self.robot.radius
        return radius <= position[0] <= self.warehouse.width - 1 - radius and radius <= position[1] <= self.warehouse.height - 1 - radius

    def _select_positions(
        self,
        requested_start: tuple[int, int] | None,
        requested_goal: tuple[int, int] | None,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        assert self.warehouse is not None
        valid = [
            (x, y)
            for y in range(self.warehouse.height)
            for x in range(self.warehouse.width)
            if self._is_valid_position((x, y))
        ]
        if requested_start is not None and requested_start not in valid:
            raise ValueError(f"Invalid fixed start position: {requested_start}")
        start = requested_start or valid[int(self.np_random.integers(len(valid)))]
        if requested_goal is not None:
            if requested_goal not in valid or requested_goal == start:
                raise ValueError(f"Invalid fixed goal position: {requested_goal}")
            candidates = [requested_goal]
        else:
            candidates = list(valid)
            self.np_random.shuffle(candidates)
        for goal in candidates:
            if goal != start and astar(start, goal, self.warehouse.width, self.warehouse.height, self.warehouse.blocked_cells) is not None:
                return start, goal
        raise RuntimeError("Could not find a reachable, distinct start/goal pair in the warehouse")
