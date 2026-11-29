"""Deterministic simultaneous-action coordinator for multiple warehouse robots."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot
from typing import Any, Iterable

import numpy as np

from ..config import SimulationConfig
from ..environment import RobotStatus, Task, TaskStatus, Warehouse
from ..planning import astar
from ..utils.geometry import GridCell
from .metrics import MultiRobotMetrics
from .multi_robot_state import MultiRobotState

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


@dataclass
class MultiRobotStepResult:
    """Result returned after one simultaneous coordinator step."""

    states: list[dict[str, object]]
    metrics: dict[str, object]
    conflicts: list[tuple[int, ...]]
    all_goals_completed: bool
    step: int


class MultiRobotCoordinator:
    """Coordinate shared five-action control for 10-20 existing warehouse robots."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        robot_count: int = 10,
        max_steps: int | None = None,
    ) -> None:
        if robot_count <= 0:
            raise ValueError("robot_count must be positive")
        self.robot_count = int(robot_count)
        self.config = config or SimulationConfig()
        self.max_steps = max_steps
        self.warehouse: Warehouse | None = None
        self.robots = []
        self.states: list[MultiRobotState] = []
        self.tasks: dict[int, Task] = {}
        self.metrics = MultiRobotMetrics(total_robots=self.robot_count)
        self.step_count = 0
        self.ended = False
        self.last_conflicts: list[tuple[int, ...]] = []
        self._rejected_conflict_ids: set[int] = set()
        self.reset(seed=self.config.random_seed)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[list[dict[str, object]], dict[str, object]]:
        """Reset robots, goals, tasks, and metrics using a deterministic seed."""
        if seed is None:
            seed = self.config.random_seed
        rng = np.random.default_rng(seed)
        coordinator_config = replace(self.config, robot_count=self.robot_count, random_seed=int(seed))
        self.warehouse = Warehouse(coordinator_config)
        self.robots = self.warehouse.robots
        valid_cells = self._valid_cells()
        if len(valid_cells) < self.robot_count * 2:
            raise ValueError(
                f"Warehouse has only {len(valid_cells)} valid cells; {self.robot_count} robots need at least {self.robot_count * 2} distinct cells"
            )
        requested_positions = options.get("robot_positions") if options else None
        requested_goals = options.get("goals") if options else None
        positions = self._choose_unique_cells(valid_cells, self.robot_count, rng, requested_positions, "robot_positions")
        remaining = [cell for cell in valid_cells if cell not in positions]
        goals = self._choose_goals(remaining, positions, rng, requested_goals)
        for robot, position in zip(self.robots, positions):
            robot.reset(position)
        self.states = []
        self.tasks = {}
        for robot_id, (robot, goal) in enumerate(zip(self.robots, goals)):
            robot.destination = goal
            state = MultiRobotState(
                robot_id=robot_id,
                position=robot.current_cell,
                goal=goal,
                previous_position=robot.current_cell,
                distance_to_goal=self._distance(robot.current_cell, goal),
            )
            self.states.append(state)
            self.tasks[robot_id] = Task(robot_id, robot.current_cell, goal, robot_id, TaskStatus.ASSIGNED, 0, None)
        self.metrics = MultiRobotMetrics(total_robots=self.robot_count)
        self.step_count = 0
        self.ended = False
        self.last_conflicts = []
        self._rejected_conflict_ids = set()
        return self._state_dicts(), self.get_metrics()

    def step(self, actions: dict[int, int] | Iterable[int]) -> MultiRobotStepResult:
        """Apply one action per robot simultaneously and return updated state/metrics."""
        if self.ended:
            raise RuntimeError("step() called after all goals were completed or the coordinator ended")
        action_map = self._validate_actions(actions)
        assert self.warehouse is not None
        current_positions = {state.robot_id: state.position for state in self.states}
        proposals = dict(current_positions)
        invalid: set[int] = set()
        for state in self.states:
            state.current_action = action_map[state.robot_id]
            if state.completed:
                continue
            delta = ACTION_DELTAS[state.current_action]
            proposed = (state.position[0] + delta[0], state.position[1] + delta[1])
            if not self._valid_position(proposed):
                invalid.add(state.robot_id)
            else:
                proposals[state.robot_id] = proposed
        conflicts = self._resolve_conflicts(current_positions, proposals, invalid)
        rejected_conflicts = set(self._rejected_conflict_ids)
        accepted = {
            robot_id
            for robot_id, proposed in proposals.items()
            if robot_id not in invalid and robot_id not in rejected_conflicts and proposed != current_positions[robot_id]
        }
        self.last_conflicts = conflicts
        for state in self.states:
            robot = self.robots[state.robot_id]
            state.previous_position = state.position
            if state.robot_id in accepted:
                state.position = proposals[state.robot_id]
                robot.position = np.asarray(state.position, dtype=float)
                robot.path_history.append(tuple(robot.position))
                robot.status = RobotStatus.MOVING
                state.conflict_wait_steps = 0
                state.last_block_reason = None
                self.metrics.total_distance += 1.0
            elif state.completed:
                robot.status = RobotStatus.COMPLETED
            elif state.robot_id in rejected_conflicts or state.robot_id in invalid:
                state.blocked_movements += int(state.robot_id in rejected_conflicts)
                state.invalid_movements += int(state.robot_id in invalid)
                robot.status = RobotStatus.BLOCKED
                state.conflict_wait_steps += int(state.robot_id in rejected_conflicts)
                state.last_block_reason = "conflict" if state.robot_id in rejected_conflicts else "invalid_move"
                self.metrics.total_blocked_movements += int(state.robot_id in rejected_conflicts)
                self.metrics.total_invalid_movements += int(state.robot_id in invalid)
            elif state.current_action == ACTION_STAY:
                robot.status = RobotStatus.IDLE
            else:
                robot.status = RobotStatus.WAITING
            state.position = tuple(np.rint(robot.position).astype(int))
            state.distance_to_goal = self._distance(state.position, state.goal)
            state.conflicts += int(state.robot_id in rejected_conflicts)
            state.collisions = 0
            robot.collision = False
        self.metrics.total_conflicts += len(conflicts)
        self.metrics.max_conflict_wait_steps = max(
            self.metrics.max_conflict_wait_steps,
            max((state.conflict_wait_steps for state in self.states), default=0),
        )
        self.step_count += 1
        self.metrics.total_steps = self.step_count
        self._complete_reached_tasks()
        if self.max_steps is not None and self.step_count >= self.max_steps:
            self.ended = True
        if all(state.completed for state in self.states):
            self.ended = True
        return MultiRobotStepResult(self._state_dicts(), self.get_metrics(), conflicts, all(state.completed for state in self.states), self.step_count)

    def assign_goal(self, robot_id: int, goal: GridCell) -> Task:
        """Assign a validated new goal and reset that robot's completion state."""
        state = self._state(robot_id)
        if not self._valid_position(goal):
            raise ValueError(f"Invalid goal position: {goal}")
        if goal == state.position:
            raise ValueError("Goal must differ from the robot's current position")
        state.goal = goal
        state.completed = False
        state.status = RobotStatus.IDLE
        state.distance_to_goal = self._distance(state.position, goal)
        robot = self.robots[robot_id]
        robot.destination = goal
        robot.status = RobotStatus.IDLE
        task = Task(robot_id, state.position, goal, robot_id, TaskStatus.ASSIGNED, self.step_count, None)
        self.tasks[robot_id] = task
        self.ended = False
        return task

    def get_metrics(self) -> dict[str, object]:
        """Return JSON-friendly metrics calculated from current coordinator state."""
        return self.metrics.as_dict(self.states)

    def planning_blocked_cells(self) -> set[GridCell]:
        """Return cells unavailable to planners; subclasses may add dynamic cells."""
        assert self.warehouse is not None
        return set(self.warehouse.blocked_cells)
    def get_astar_actions(self) -> dict[int, int]:
        """Return A* actions planned around current robot occupancy."""
        assert self.warehouse is not None
        actions: dict[int, int] = {}
        positions = {state.robot_id: state.position for state in self.states}
        planning_order = sorted(self.states, key=lambda state: (-state.conflict_wait_steps, state.robot_id))
        for state in planning_order:
            if state.completed:
                actions[state.robot_id] = ACTION_STAY
                continue
            occupied = {position for robot_id, position in positions.items() if robot_id != state.robot_id}
            path = astar(state.position, state.goal, self.warehouse.width, self.warehouse.height, self.planning_blocked_cells() | occupied)
            actions[state.robot_id] = ACTION_STAY
            if path and len(path) > 1:
                delta = (path[1][0] - path[0][0], path[1][1] - path[0][1])
                actions[state.robot_id] = next(action for action, direction in ACTION_DELTAS.items() if direction == delta)
        return actions

    def _complete_reached_tasks(self) -> None:
        for state in self.states:
            if state.completed or state.position != state.goal:
                continue
            state.completed = True
            state.status = RobotStatus.COMPLETED
            self.robots[state.robot_id].status = RobotStatus.COMPLETED
            task = self.tasks[state.robot_id]
            if task.status != TaskStatus.COMPLETED:
                task.complete(self.step_count)
                self.metrics.completed_robots += 1

    def _resolve_conflicts(
        self,
        current: dict[int, GridCell],
        proposals: dict[int, GridCell],
        invalid: set[int],
    ) -> list[tuple[int, ...]]:
        conflicts: list[tuple[int, ...]] = []
        conflict_ids: set[int] = set()
        destination_groups: dict[GridCell, list[int]] = {}
        for robot_id, proposed in proposals.items():
            if robot_id not in invalid and proposed != current[robot_id]:
                destination_groups.setdefault(proposed, []).append(robot_id)
        for robot_ids in destination_groups.values():
            if len(robot_ids) > 1:
                winner = min(robot_ids, key=lambda robot_id: (self.states[robot_id].conflict_wait_steps, robot_id))
                conflicts.append(tuple(sorted(robot_ids)))
                conflict_ids.update(robot_id for robot_id in robot_ids if robot_id != winner)
        for first_id in sorted(current):
            for second_id in sorted(current):
                if first_id >= second_id or first_id in invalid or second_id in invalid:
                    continue
                if proposals[first_id] == current[second_id] and proposals[second_id] == current[first_id] and proposals[first_id] != current[first_id]:
                    conflicts.append((first_id, second_id))
                    conflict_ids.update((first_id, second_id))
        changed = True
        while changed:
            changed = False
            for robot_id, proposed in proposals.items():
                if robot_id in invalid or robot_id in conflict_ids or proposed == current[robot_id]:
                    continue
                occupant = next((other_id for other_id, position in current.items() if other_id != robot_id and position == proposed), None)
                if occupant is not None and (occupant in conflict_ids or proposals[occupant] == current[occupant]):
                    conflicts.append((robot_id, occupant))
                    conflict_ids.update((robot_id, occupant))
                    changed = True
        self._rejected_conflict_ids = conflict_ids
        return self._unique_conflicts(conflicts)

    @staticmethod
    def _unique_conflicts(conflicts: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
        seen: set[tuple[int, ...]] = set()
        result = []
        for conflict in conflicts:
            normalized = tuple(sorted(set(conflict)))
            if normalized not in seen:
                seen.add(normalized)
                result.append(normalized)
        return result

    def _validate_actions(self, actions: dict[int, int] | Iterable[int]) -> dict[int, int]:
        if isinstance(actions, dict):
            if set(actions) != set(range(self.robot_count)):
                raise ValueError(f"actions must contain exactly robot IDs 0 through {self.robot_count - 1}")
            values = actions
        else:
            values_list = list(actions)
            if len(values_list) != self.robot_count:
                raise ValueError(f"Expected {self.robot_count} actions, received {len(values_list)}")
            values = dict(enumerate(values_list))
        validated: dict[int, int] = {}
        for robot_id in range(self.robot_count):
            action = values[robot_id]
            if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or int(action) not in ACTION_DELTAS:
                raise ValueError(f"Action for robot {robot_id} must be an integer in [0, 4]")
            validated[robot_id] = int(action)
        return validated

    def _valid_cells(self) -> list[GridCell]:
        assert self.warehouse is not None
        return [
            (x, y)
            for y in range(self.warehouse.height)
            for x in range(self.warehouse.width)
            if self._valid_position((x, y))
        ]

    def _valid_position(self, position: GridCell) -> bool:
        assert self.warehouse is not None
        if not self.warehouse.in_bounds(position) or position in self.planning_blocked_cells():
            return False
        radius = self.config.robot_radius
        return radius <= position[0] <= self.warehouse.width - 1 - radius and radius <= position[1] <= self.warehouse.height - 1 - radius

    def _choose_unique_cells(
        self,
        valid_cells: list[GridCell],
        count: int,
        rng: np.random.Generator,
        requested: Any,
        name: str,
    ) -> list[GridCell]:
        if requested is not None:
            positions = [tuple(map(int, position)) for position in requested]
            if len(positions) != count or len(set(positions)) != count or any(position not in valid_cells for position in positions):
                raise ValueError(f"{name} must contain {count} unique valid cells")
            return positions
        shuffled = list(valid_cells)
        rng.shuffle(shuffled)
        return shuffled[:count]

    def _choose_goals(
        self,
        remaining: list[GridCell],
        positions: list[GridCell],
        rng: np.random.Generator,
        requested: Any,
    ) -> list[GridCell]:
        if requested is not None:
            goals = [tuple(map(int, goal)) for goal in requested]
            if len(goals) != self.robot_count or len(set(goals)) != self.robot_count or any(goal not in self._valid_cells() for goal in goals):
                raise ValueError(f"goals must contain {self.robot_count} unique valid cells")
            if any(goal == position for goal, position in zip(goals, positions)):
                raise ValueError("A robot goal cannot equal its start position")
            return goals
        shuffled = list(remaining)
        rng.shuffle(shuffled)
        if len(shuffled) < self.robot_count:
            raise ValueError("Not enough distinct valid cells for robot goals")
        return shuffled[: self.robot_count]

    def _state(self, robot_id: int) -> MultiRobotState:
        if not isinstance(robot_id, (int, np.integer)) or not 0 <= int(robot_id) < self.robot_count:
            raise KeyError(f"Unknown robot ID: {robot_id}")
        return self.states[int(robot_id)]

    def _state_dicts(self) -> list[dict[str, object]]:
        return [state.to_dict() for state in self.states]

    @staticmethod
    def _distance(first: GridCell, second: GridCell) -> float:
        return hypot(first[0] - second[0], first[1] - second[1])
