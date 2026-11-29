"""Geometry helpers shared by the simulation and renderer."""

from __future__ import annotations

from math import hypot
from typing import Iterable

import numpy as np

GridCell = tuple[int, int]


def distance(first: Iterable[float], second: Iterable[float]) -> float:
    """Return Euclidean distance between two 2D points."""
    first_array = np.asarray(tuple(first), dtype=float)
    second_array = np.asarray(tuple(second), dtype=float)
    return float(np.linalg.norm(first_array - second_array))


def cells_in_rectangle(x: int, y: int, width: int, height: int) -> set[GridCell]:
    """Return all grid cells covered by a half-open rectangle."""
    return {(column, row) for column in range(x, x + width) for row in range(y, y + height)}


def manhattan(first: GridCell, second: GridCell) -> int:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def is_adjacent(first: GridCell, second: GridCell) -> bool:
    return hypot(first[0] - second[0], first[1] - second[1]) == 1
