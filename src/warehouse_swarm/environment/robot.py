"""Kinematic robot model used by the foundation simulator."""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..utils.geometry import GridCell, distance


class RobotStatus(str, Enum):
    IDLE = "idle"
    MOVING = "moving"
    COMPLETED = "completed"
    WAITING = "waiting"
    BLOCKED = "blocked"


@dataclass
class Robot:
    robot_id: int
    position: np.ndarray
    radius: float = 0.32
    speed: float = 5.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    destination: GridCell | None = None
    status: RobotStatus = RobotStatus.IDLE
    path: list[GridCell] = field(default_factory=list)
    path_history: list[tuple[float, float]] = field(default_factory=list)
    collision: bool = False

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float)
        self.velocity = np.asarray(self.velocity, dtype=float)
        self.path_history.append(self.position.copy())

    @property
    def current_cell(self) -> GridCell:
        return tuple(np.rint(self.position).astype(int))  # type: ignore[return-value]

    def assign_destination(self, destination: GridCell, path: list[GridCell]) -> None:
        self.destination = destination
        self.path = list(path[1:]) if path and path[0] == self.current_cell else list(path)
        self.status = RobotStatus.MOVING if self.path else RobotStatus.COMPLETED
        self.velocity[:] = 0.0

    def update(self, delta_time: float) -> None:
        if self.status != RobotStatus.MOVING or not self.path:
            self.velocity[:] = 0.0
            return
        target = np.asarray(self.path[0], dtype=float)
        offset = target - self.position
        remaining = float(np.linalg.norm(offset))
        travel = self.speed * delta_time
        if remaining <= travel or remaining < 1e-9:
            self.position = target
            self.path.pop(0)
            self.velocity[:] = 0.0 if not self.path else (np.asarray(self.path[0], dtype=float) - self.position)
            if not self.path:
                self.status = RobotStatus.COMPLETED
        else:
            self.velocity = offset / remaining * self.speed
            self.position += self.velocity * delta_time
        self.path_history.append(tuple(self.position))

    def distance_to(self, other: "Robot") -> float:
        return distance(self.position, other.position)

    def reset(self, position: GridCell) -> None:
        self.position = np.asarray(position, dtype=float)
        self.velocity[:] = 0.0
        self.destination = None
        self.status = RobotStatus.IDLE
        self.path.clear()
        self.path_history = [tuple(self.position)]
        self.collision = False
