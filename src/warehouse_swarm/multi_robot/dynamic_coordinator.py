"""Dynamic-obstacle extension with safe atomic movement and replanning."""

from __future__ import annotations

from typing import Any, Iterable

from ..planning import astar
from ..utils.geometry import GridCell, cells_in_rectangle
from .battery_coordinator import BatteryAwareMultiRobotCoordinator
from .coordinator import ACTION_STAY, MultiRobotStepResult
from .dynamic_obstacle import DynamicObstacle


class DynamicObstacleCoordinator(BatteryAwareMultiRobotCoordinator):
    """Phase 6 coordinator preserving battery, charging, and conflict APIs."""

    def __init__(self, *args, dynamic_obstacles_enabled: bool | None = None, **kwargs) -> None:
        self.dynamic_obstacles_enabled = dynamic_obstacles_enabled
        self.dynamic_obstacles: list[DynamicObstacle] = []
        super().__init__(*args, **kwargs)
        if self.dynamic_obstacles_enabled is None:
            self.dynamic_obstacles_enabled = self.config.dynamic_obstacles_enabled
        self._create_dynamic_obstacles()

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        result = super().reset(seed=seed, options=options)
        self._create_dynamic_obstacles()
        self._sync_dynamic_metrics()
        return self._state_dicts(), self.get_metrics()

    def planning_blocked_cells(self) -> set[GridCell]:
        blocked = super().planning_blocked_cells()
        blocked.update(obstacle.position for obstacle in self.dynamic_obstacles if obstacle.active)
        return blocked

    def step(self, actions: dict[int, int] | Iterable[int] | None = None) -> MultiRobotStepResult:
        if self.dynamic_obstacles_enabled:
            self._move_dynamic_obstacles()
            self._invalidate_and_replan()
        result = super().step(actions)
        self._sync_dynamic_metrics()
        result.states = self._state_dicts()
        result.metrics = self.get_metrics()
        return result

    def _create_dynamic_obstacles(self) -> None:
        enabled = self.dynamic_obstacles_enabled
        if enabled is None:
            enabled = self.config.dynamic_obstacles_enabled
        self.dynamic_obstacles = []
        if not enabled:
            return
        assert self.warehouse is not None
        static = set(self.warehouse.shelf_cells) | {station.position for station in self.stations}
        robot_cells = {robot.current_cell for robot in self.robots}
        candidates = [
            (x, y) for y in range(2, self.warehouse.height - 2) for x in range(2, self.warehouse.width - 2)
            if (x, y) not in static and (x, y) not in robot_cells
        ]
        for obstacle_id, position in enumerate(candidates[: self.config.dynamic_obstacle_count]):
            pattern = self.config.dynamic_obstacle_pattern
            if pattern == "back_and_forth":
                pattern = "horizontal" if obstacle_id % 2 == 0 else "vertical"
            self.dynamic_obstacles.append(
                DynamicObstacle(
                    obstacle_id,
                    position,
                    pattern,
                    max(1, self.config.dynamic_obstacle_interval),
                    True,
                    1,
                    (2, self.warehouse.width - 3, 2, self.warehouse.height - 3),
                )
            )

    def _move_dynamic_obstacles(self) -> None:
        if not self.dynamic_obstacles or (self.step_count + 1) % max(1, self.config.dynamic_obstacle_interval) != 0:
            return
        assert self.warehouse is not None
        current = {obstacle.position for obstacle in self.dynamic_obstacles if obstacle.active}
        robot_cells = {robot.current_cell for robot in self.robots}
        stations = {station.position for station in self.stations}
        static = set(self.warehouse.shelf_cells)
        proposals: dict[int, GridCell] = {}
        for obstacle in self.dynamic_obstacles:
            proposed = obstacle.proposed_position()
            x0, x1, y0, y1 = obstacle.bounds or (1, self.warehouse.width - 2, 1, self.warehouse.height - 2)
            if not (x0 <= proposed[0] <= x1 and y0 <= proposed[1] <= y1):
                obstacle.reverse()
                proposed = obstacle.proposed_position()
            if proposed in robot_cells or proposed in stations or proposed in static or proposed in current - {obstacle.position}:
                self.metrics.blocked_obstacle_moves += 1
                if self.config.dynamic_obstacle_pause_at_boundary:
                    continue
                obstacle.reverse()
                proposed = obstacle.proposed_position()
            if proposed not in robot_cells and proposed not in stations and proposed not in static and proposed not in current - {obstacle.position}:
                proposals[obstacle.obstacle_id] = proposed
        for obstacle in self.dynamic_obstacles:
            if obstacle.obstacle_id in proposals:
                obstacle.position = proposals[obstacle.obstacle_id]
                self.metrics.obstacle_movements += 1

    def _invalidate_and_replan(self) -> None:
        assert self.warehouse is not None
        dynamic_cells = {obstacle.position for obstacle in self.dynamic_obstacles if obstacle.active}
        occupied = {robot.current_cell for robot in self.robots}
        for state in self.states:
            if state.completed or state.charging:
                continue
            goal = state.goal
            if state.assigned_station_id is not None and self.charging_manager is not None:
                goal = self.charging_manager._station(state.assigned_station_id).position
            old_path = astar(
                state.position,
                goal,
                self.warehouse.width,
                self.warehouse.height,
                set(self.warehouse.blocked_cells) | (occupied - {state.position}),
            )
            path = astar(state.position, goal, self.warehouse.width, self.warehouse.height, self.planning_blocked_cells() | (occupied - {state.position}))
            next_cell = path[1] if path and len(path) > 1 else None
            old_next_cell = old_path[1] if old_path and len(old_path) > 1 else None
            if old_next_cell in dynamic_cells or path is None:
                self.metrics.path_invalidations += 1
                self.metrics.replanning_attempts += 1
                if path is None:
                    self.metrics.failed_replans += 1
                    state.last_block_reason = "blocked_by_dynamic_obstacle" if dynamic_cells else "no_replan_path"
                    self.metrics.dynamic_obstacle_blocked_steps += 1
                    continue
                self.metrics.successful_replans += 1
                state.last_block_reason = "replanned"

    def _sync_dynamic_metrics(self) -> None:
        self.metrics.dynamic_obstacle_count = len(self.dynamic_obstacles)
        self.metrics.active_dynamic_obstacles = sum(obstacle.active for obstacle in self.dynamic_obstacles)
