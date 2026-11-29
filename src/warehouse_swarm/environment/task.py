"""Task model and lifecycle."""

from dataclasses import dataclass
from enum import Enum

from ..utils.geometry import GridCell


class TaskStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    COMPLETED = "completed"


@dataclass
class Task:
    task_id: int
    pickup: GridCell
    destination: GridCell
    assigned_robot_id: int | None = None
    status: TaskStatus = TaskStatus.PENDING
    assigned_step: int | None = None
    completed_step: int | None = None

    def assign(self, robot_id: int, step: int = 0) -> None:
        self.assigned_robot_id = robot_id
        self.assigned_step = step
        self.status = TaskStatus.ASSIGNED

    def complete(self, step: int) -> None:
        self.completed_step = step
        self.status = TaskStatus.COMPLETED
