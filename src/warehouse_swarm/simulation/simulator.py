"""Simulation orchestration, task assignment, and baseline metrics."""

from dataclasses import dataclass, field

import numpy as np

from ..config import SimulationConfig
from ..environment import Task, TaskStatus, Warehouse
from ..planning import astar
from ..utils.geometry import GridCell


@dataclass
class SimulationMetrics:
    completed_tasks: int = 0
    total_steps: int = 0
    collisions: int = 0
    path_lengths: list[int] = field(default_factory=list)
    completion_times: list[int] = field(default_factory=list)

    @property
    def average_path_length(self) -> float:
        return float(np.mean(self.path_lengths)) if self.path_lengths else 0.0

    @property
    def average_task_completion_time(self) -> float:
        return float(np.mean(self.completion_times)) if self.completion_times else 0.0


class Simulation:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.warehouse = Warehouse(config)
        self.metrics = SimulationMetrics()
        self.tasks: list[Task] = []
        self.reset()

    def reset(self) -> None:
        self.warehouse.reset()
        self.metrics = SimulationMetrics()
        self.tasks = []
        self._assign_initial_destinations()

    def _assign_initial_destinations(self) -> None:
        available = [
            (x, y)
            for y in range(1, self.warehouse.height - 1)
            for x in range(1, self.warehouse.width - 1)
            if not self.warehouse.is_blocked((x, y))
        ]
        rng = np.random.default_rng(self.config.random_seed + 1)
        rng.shuffle(available)
        for robot, destination in zip(self.warehouse.robots, available[: len(self.warehouse.robots)]):
            self.assign_task(robot.robot_id, destination)

    def assign_task(self, robot_id: int, destination: GridCell) -> Task:
        """Assign a destination through the future GUI-compatible API."""
        robot = self._robot(robot_id)
        if not self.warehouse.in_bounds(destination) or self.warehouse.is_blocked(destination):
            raise ValueError(f"Destination {destination} is unavailable")
        path = astar(robot.current_cell, destination, self.warehouse.width, self.warehouse.height, self.warehouse.blocked_cells)
        if path is None:
            raise ValueError(f"No path from {robot.current_cell} to {destination}")
        task = Task(len(self.tasks), robot.current_cell, destination)
        task.assign(robot_id, self.warehouse.step_count)
        robot.assign_destination(destination, path)
        self.tasks.append(task)
        self.metrics.path_lengths.append(len(path) - 1)
        return task

    def step(self, delta_time: float | None = None) -> None:
        if delta_time is None:
            delta_time = self.config.step_duration
        self.warehouse.step(delta_time)
        self.metrics.total_steps += 1
        self.metrics.collisions = self.warehouse.collision_count
        for task in self.tasks:
            if task.status == TaskStatus.ASSIGNED:
                robot = self._robot(task.assigned_robot_id) if task.assigned_robot_id is not None else None
                if robot is not None and robot.status.value == "completed":
                    task.complete(self.warehouse.step_count)
                    self.metrics.completed_tasks += 1
                    if task.assigned_step is not None:
                        self.metrics.completion_times.append(self.warehouse.step_count - task.assigned_step)

    def run_until_complete(self) -> None:
        while self.metrics.completed_tasks < len(self.tasks) and self.metrics.total_steps < self.config.max_steps:
            self.step()

    def _robot(self, robot_id: int):
        try:
            return next(robot for robot in self.warehouse.robots if robot.robot_id == robot_id)
        except StopIteration as error:
            raise KeyError(f"Unknown robot ID: {robot_id}") from error
