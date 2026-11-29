"""Obstacle model."""

from dataclasses import dataclass

from ..utils.geometry import GridCell


@dataclass(frozen=True)
class Obstacle:
    """A dynamic rectangular obstacle occupying grid cells."""

    obstacle_id: int
    position: GridCell
    size: tuple[int, int] = (1, 1)

    @property
    def occupied_cells(self) -> set[GridCell]:
        x, y = self.position
        width, height = self.size
        return {(column, row) for column in range(x, x + width) for row in range(y, y + height)}
