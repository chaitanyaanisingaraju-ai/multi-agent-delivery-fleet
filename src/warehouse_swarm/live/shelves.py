"""Named storage locations: shelf blocks and dispatch bays.

The simulator's tasks were previously "go to some free cell", which is fine for
training but meaningless to a person watching.  Here every block of shelving
gets a name (A1-A4 along the top aisles, B1-B4 along the bottom) and a set of
*access points* -- the aisle cells a robot can actually stand in to reach it,
since the shelf cells themselves are solid.  Dispatch bays on the right-hand
wall give deliveries somewhere to go.

That turns a goal into something you can say out loud: "Robot 3, go to A2".
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable

from ..config import SimulationConfig
from ..utils.geometry import GridCell, cells_in_rectangle


class LocationKind(str, Enum):
    SHELF = "shelf"
    DISPATCH = "dispatch"


@dataclass(frozen=True)
class Location:
    """A named place in the warehouse a robot can be sent to."""

    name: str
    kind: LocationKind
    cells: frozenset[GridCell]
    access_points: tuple[GridCell, ...]
    centre: tuple[float, float]

    @property
    def label(self) -> str:
        return self.name

    @property
    def description(self) -> str:
        if self.kind is LocationKind.SHELF:
            return f"Shelf {self.name}"
        return f"Dispatch {self.name}"

    def nearest_access_point(self, origin: GridCell, distance: Callable[[GridCell], float]) -> GridCell | None:
        """Pick the access point that is cheapest to reach from ``origin``."""
        reachable = [
            (distance(point), point)
            for point in self.access_points
            if distance(point) != float("inf")
        ]
        if not reachable:
            return None
        return min(reachable)[1]


def _row_letter(index: int) -> str:
    return chr(ord("A") + index)


def build_shelf_locations(
    config: SimulationConfig,
    is_free: Callable[[GridCell], bool],
) -> list[Location]:
    """Name every shelf rectangle and find the aisle cells that serve it.

    Rectangles are grouped into rows by their y coordinate and lettered from the
    top, then numbered left to right -- so the top-left block is A1 and the
    bottom-right is B4, which is how a warehouse plan would label them.
    """
    rectangles = list(config.warehouse.shelf_rectangles)
    if not rectangles:
        return []

    # Group rectangles into rows: same y, ordered top to bottom.
    rows: dict[int, list[tuple[int, int, int, int]]] = {}
    for rectangle in rectangles:
        rows.setdefault(int(rectangle[1]), []).append(tuple(int(value) for value in rectangle))

    locations: list[Location] = []
    for row_index, y in enumerate(sorted(rows)):
        for column_index, rectangle in enumerate(sorted(rows[y], key=lambda item: item[0])):
            x, top, width, height = rectangle
            cells = frozenset(cells_in_rectangle(x, top, width, height))
            locations.append(
                Location(
                    name=f"{_row_letter(row_index)}{column_index + 1}",
                    kind=LocationKind.SHELF,
                    cells=cells,
                    access_points=_access_points(rectangle, is_free),
                    centre=(x + width / 2.0, top + height / 2.0),
                )
            )
    return locations


def _access_points(
    rectangle: tuple[int, int, int, int],
    is_free: Callable[[GridCell], bool],
) -> tuple[GridCell, ...]:
    """Free aisle cells hugging a shelf block, left and right faces first.

    The long faces are where a robot would actually pick from, so they are
    listed before the short end caps.
    """
    x, y, width, height = rectangle
    sides: list[GridCell] = []
    for row in range(y, y + height):
        sides.append((x - 1, row))
        sides.append((x + width, row))
    for column in range(x, x + width):
        sides.append((column, y - 1))
        sides.append((column, y + height))
    return tuple(cell for cell in sides if is_free(cell))


def build_dispatch_locations(
    config: SimulationConfig,
    is_free: Callable[[GridCell], bool],
    shelf_locations: Iterable[Location],
    count: int = 3,
) -> list[Location]:
    """Place dispatch bays down the right-hand wall, clear of everything else.

    Deliveries need a destination that is not a shelf, otherwise every task
    looks the same and the robots never cross the full width of the floor.
    """
    width = config.warehouse.width
    height = config.warehouse.height
    occupied: set[GridCell] = set()
    for location in shelf_locations:
        occupied |= location.cells

    column = None
    for candidate in range(width - 3, width // 2, -1):
        if all(is_free((candidate, row)) for row in range(2, height - 2, 4)):
            column = candidate
            break
    if column is None:
        column = width - 3

    bays: list[Location] = []
    spacing = max(1, (height - 8) // max(1, count))
    for index in range(count):
        row = 4 + index * spacing
        cell = (column, min(height - 3, row))
        if not is_free(cell) or cell in occupied:
            continue
        neighbours = tuple(
            point
            for point in ((cell[0] - 1, cell[1]), (cell[0], cell[1] - 1), (cell[0], cell[1] + 1))
            if is_free(point)
        )
        bays.append(
            Location(
                name=f"D{index + 1}",
                kind=LocationKind.DISPATCH,
                cells=frozenset({cell}),
                access_points=(cell,) + neighbours,
                centre=(cell[0] + 0.5, cell[1] + 0.5),
            )
        )
    return bays
