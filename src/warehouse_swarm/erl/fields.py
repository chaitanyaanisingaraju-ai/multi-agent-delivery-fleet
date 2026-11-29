"""Breadth-first shortest-path distance fields over the static warehouse map.

The existing coordinator calls A* once per robot per step to decide whether a
robot must charge and where it should move.  Profiling showed that this single
pattern accounts for roughly 95 percent of a simulation step, which makes
population-based training impractical.  A distance field answers the same
question -- "how many grid moves separate this cell from that target?" -- for
every cell at once, in a single breadth-first sweep per target.  The fields are
rebuilt when the warehouse is reset and then reused for the whole episode.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Iterable

import numpy as np

from ..utils.geometry import GridCell

#: Grid moves in the same order as the shared action mapping (up, down, left, right).
NEIGHBOUR_DELTAS: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))

#: Value stored for cells that no path can reach.
UNREACHABLE = -1


def build_free_mask(width: int, height: int, is_free: Callable[[GridCell], bool]) -> np.ndarray:
    """Return a ``[height, width]`` boolean mask of traversable cells.

    ``is_free`` is normally the coordinator's own position validator, so the
    mask agrees exactly with the movement rules used when actions are committed.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    mask = np.zeros((height, width), dtype=bool)
    for y in range(height):
        for x in range(width):
            mask[y, x] = bool(is_free((x, y)))
    return mask


def distance_field(source: GridCell, free_mask: np.ndarray) -> np.ndarray:
    """Return an ``int32`` field of shortest cardinal distances from ``source``.

    Unreachable cells and blocked cells hold :data:`UNREACHABLE`.  The sweep runs
    on a flat Python list because indexing a NumPy array cell by cell inside the
    breadth-first loop is markedly slower than plain list indexing.
    """
    height, width = free_mask.shape
    field = [UNREACHABLE] * (width * height)
    source_x, source_y = int(source[0]), int(source[1])
    if not (0 <= source_x < width and 0 <= source_y < height) or not free_mask[source_y, source_x]:
        return np.asarray(field, dtype=np.int32).reshape(height, width)
    flat_free = free_mask.reshape(-1).tolist()
    start_index = source_y * width + source_x
    field[start_index] = 0
    queue: deque[int] = deque((start_index,))
    while queue:
        index = queue.popleft()
        next_distance = field[index] + 1
        x = index % width
        y = index // width
        if y > 0:
            north = index - width
            if flat_free[north] and field[north] == UNREACHABLE:
                field[north] = next_distance
                queue.append(north)
        if y < height - 1:
            south = index + width
            if flat_free[south] and field[south] == UNREACHABLE:
                field[south] = next_distance
                queue.append(south)
        if x > 0:
            west = index - 1
            if flat_free[west] and field[west] == UNREACHABLE:
                field[west] = next_distance
                queue.append(west)
        if x < width - 1:
            east = index + 1
            if flat_free[east] and field[east] == UNREACHABLE:
                field[east] = next_distance
                queue.append(east)
    return np.asarray(field, dtype=np.int32).reshape(height, width)


class DistanceFieldCache:
    """Cache one distance field per target cell over a fixed free-cell mask."""

    def __init__(self, free_mask: np.ndarray) -> None:
        self.free_mask = free_mask
        self.height, self.width = free_mask.shape
        self._fields: dict[GridCell, np.ndarray] = {}

    def field(self, target: GridCell) -> np.ndarray:
        """Return (and memoize) the distance field for ``target``."""
        key = (int(target[0]), int(target[1]))
        cached = self._fields.get(key)
        if cached is None:
            cached = distance_field(key, self.free_mask)
            self._fields[key] = cached
        return cached

    def warm(self, targets: Iterable[GridCell]) -> None:
        """Pre-compute fields for every target in ``targets``."""
        for target in targets:
            self.field(target)

    def distance(self, target: GridCell, cell: GridCell) -> float:
        """Return the shortest-path distance from ``cell`` to ``target``.

        Unreachable pairs return ``inf`` so callers can compare distances
        directly without special-casing the sentinel value.
        """
        x, y = int(cell[0]), int(cell[1])
        if not (0 <= x < self.width and 0 <= y < self.height):
            return float("inf")
        value = int(self.field(target)[y, x])
        return float("inf") if value == UNREACHABLE else float(value)

    def descend(
        self,
        target: GridCell,
        cell: GridCell,
        avoid: set[GridCell] | frozenset[GridCell] = frozenset(),
        forbidden: set[GridCell] | frozenset[GridCell] = frozenset(),
    ) -> GridCell | None:
        """Return the next cell on a shortest path from ``cell`` towards ``target``.

        Neighbours in ``avoid`` (typically cells held by other robots) are
        skipped when an alternative exists but may still be returned as a last
        resort, mirroring the occupancy-aware A* calls the coordinator used to
        make.  Neighbours in ``forbidden`` are never returned.  ``None`` means no
        strictly improving neighbour is available.
        """
        field = self.field(target)
        x, y = int(cell[0]), int(cell[1])
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None
        current = int(field[y, x])
        if current in (UNREACHABLE, 0):
            return None
        fallback: GridCell | None = None
        for dx, dy in NEIGHBOUR_DELTAS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                continue
            value = int(field[ny, nx])
            if value == UNREACHABLE or value >= current:
                continue
            candidate = (nx, ny)
            if candidate in forbidden:
                continue
            if candidate in avoid:
                fallback = fallback or candidate
                continue
            return candidate
        return fallback

    @property
    def size(self) -> int:
        """Number of cached fields; useful in tests and diagnostics."""
        return len(self._fields)

    def clear(self) -> None:
        self._fields.clear()
