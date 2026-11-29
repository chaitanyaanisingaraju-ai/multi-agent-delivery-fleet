"""Deterministic warehouse map and resettable world state."""

from dataclasses import dataclass, field

import numpy as np

from ..config import SimulationConfig
from ..utils.geometry import GridCell, cells_in_rectangle
from .obstacle import Obstacle
from .robot import Robot


@dataclass
class Warehouse:
    config: SimulationConfig
    shelf_cells: set[GridCell] = field(default_factory=set)
    obstacles: list[Obstacle] = field(default_factory=list)
    robots: list[Robot] = field(default_factory=list)
    step_count: int = 0
    collision_count: int = 0

    def __post_init__(self) -> None:
        self.reset()

    @property
    def width(self) -> int:
        return self.config.warehouse.width

    @property
    def height(self) -> int:
        return self.config.warehouse.height

    @property
    def blocked_cells(self) -> set[GridCell]:
        blocked = set(self.shelf_cells)
        for obstacle in self.obstacles:
            blocked.update(obstacle.occupied_cells)
        return blocked

    def reset(self) -> None:
        rng = np.random.default_rng(self.config.random_seed)
        self.shelf_cells = set()
        for rectangle in self.config.warehouse.shelf_rectangles:
            self.shelf_cells.update(cells_in_rectangle(*rectangle))
        available = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.shelf_cells and x not in (0, self.width - 1) and y not in (0, self.height - 1)
        ]
        rng.shuffle(available)
        robot_cells = available[: self.config.robot_count]
        obstacle_cells = available[self.config.robot_count : self.config.robot_count + self.config.obstacle_count]
        self.robots = [
            Robot(robot_id=index, position=np.asarray(cell, dtype=float), radius=self.config.robot_radius, speed=self.config.robot_speed)
            for index, cell in enumerate(robot_cells)
        ]
        self.obstacles = [Obstacle(index, cell) for index, cell in enumerate(obstacle_cells)]
        self.step_count = 0
        self.collision_count = 0

    def in_bounds(self, cell: GridCell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def is_blocked(self, cell: GridCell, include_robots: bool = False) -> bool:
        occupied = self.blocked_cells
        if include_robots:
            occupied = occupied | {robot.current_cell for robot in self.robots}
        return cell in occupied

    def detect_collisions(self) -> int:
        new_collisions = 0
        for robot in self.robots:
            robot.collision = robot.current_cell in self.blocked_cells or not self.in_bounds(robot.current_cell)
        for index, first in enumerate(self.robots):
            for second in self.robots[index + 1 :]:
                if first.distance_to(second) < self.config.collision_distance:
                    if not first.collision and not second.collision:
                        new_collisions += 1
                    first.collision = second.collision = True
        self.collision_count += new_collisions
        return new_collisions

    def step(self, delta_time: float) -> int:
        for robot in self.robots:
            robot.update(delta_time)
        self.step_count += 1
        return self.detect_collisions()
