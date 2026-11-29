"""Deterministic moving obstacle model."""

from dataclasses import dataclass

from ..utils.geometry import GridCell


@dataclass
class DynamicObstacle:
    obstacle_id: int
    position: GridCell
    pattern: str = "horizontal"
    movement_interval: int = 5
    active: bool = True
    direction: int = 1
    bounds: tuple[int, int, int, int] | None = None

    def proposed_position(self) -> GridCell:
        x, y = self.position
        if self.pattern == "vertical":
            return (x, y + self.direction)
        return (x + self.direction, y)

    def reverse(self) -> None:
        self.direction *= -1
