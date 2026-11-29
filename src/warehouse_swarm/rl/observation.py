"""Observation layout for the warehouse navigation environment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..environment import Robot, Warehouse


OBS_ROBOT_X = 0
OBS_ROBOT_Y = 1
OBS_GOAL_X = 2
OBS_GOAL_Y = 3
OBS_RELATIVE_X = 4
OBS_RELATIVE_Y = 5
OBS_DISTANCE_UP = 6
OBS_DISTANCE_DOWN = 7
OBS_DISTANCE_LEFT = 8
OBS_DISTANCE_RIGHT = 9
OBS_PROGRESS = 10
OBSERVATION_SIZE = 11


def build_observation(
    robot: "Robot",
    goal: tuple[int, int],
    warehouse: "Warehouse",
    step_count: int,
    max_episode_steps: int,
) -> np.ndarray:
    """Build a finite float32 vector normalized to the observation bounds."""
    position = robot.position
    scale_x = max(1.0, warehouse.width - 1.0)
    scale_y = max(1.0, warehouse.height - 1.0)
    max_distance = float(max(warehouse.width, warehouse.height))
    relative_x = (goal[0] - position[0]) / scale_x
    relative_y = (goal[1] - position[1]) / scale_y
    distances = _directional_clearance(robot.current_cell, warehouse) / max_distance
    progress = min(1.0, max(0.0, step_count / max(1, max_episode_steps)))
    values = np.array(
        [
            position[0] / scale_x,
            position[1] / scale_y,
            goal[0] / scale_x,
            goal[1] / scale_y,
            relative_x,
            relative_y,
            distances[0],
            distances[1],
            distances[2],
            distances[3],
            progress,
        ],
        dtype=np.float32,
    )
    return np.clip(values, -1.0, 1.0)


def _directional_clearance(cell: tuple[int, int], warehouse: "Warehouse") -> np.ndarray:
    """Return open-cell counts toward up, down, left, and right boundaries."""
    directions = ((0, -1), (0, 1), (-1, 0), (1, 0))
    clearances: list[int] = []
    blocked = warehouse.blocked_cells
    for dx, dy in directions:
        current = cell
        distance = 0
        while True:
            current = (current[0] + dx, current[1] + dy)
            if not warehouse.in_bounds(current) or current in blocked:
                break
            distance += 1
        clearances.append(distance)
    return np.asarray(clearances, dtype=np.float32)
