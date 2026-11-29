"""Grid-based A* baseline planner, independent of simulation and rendering."""

from heapq import heappop, heappush
from itertools import count

from ..utils.geometry import GridCell, manhattan


_CARDINAL_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def astar(
    start: GridCell,
    goal: GridCell,
    width: int,
    height: int,
    blocked: set[GridCell] | frozenset[GridCell],
) -> list[GridCell] | None:
    """Find a shortest cardinal-grid path, returning ``None`` when unreachable."""
    if not (0 <= start[0] < width and 0 <= start[1] < height):
        return None
    if not (0 <= goal[0] < width and 0 <= goal[1] < height) or start in blocked or goal in blocked:
        return None
    frontier: list[tuple[int, int, GridCell]] = []
    sequence = count()
    heappush(frontier, (manhattan(start, goal), next(sequence), start))
    came_from: dict[GridCell, GridCell | None] = {start: None}
    cost_so_far = {start: 0}
    while frontier:
        _, _, current = heappop(frontier)
        if current == goal:
            path = [current]
            while came_from[path[-1]] is not None:
                path.append(came_from[path[-1]])  # type: ignore[arg-type]
            return list(reversed(path))
        for dx, dy in _CARDINAL_DIRECTIONS:
            neighbor = (current[0] + dx, current[1] + dy)
            if not (0 <= neighbor[0] < width and 0 <= neighbor[1] < height) or neighbor in blocked:
                continue
            new_cost = cost_so_far[current] + 1
            if new_cost < cost_so_far.get(neighbor, float("inf")):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                heappush(frontier, (new_cost + manhattan(neighbor, goal), next(sequence), neighbor))
    return None
