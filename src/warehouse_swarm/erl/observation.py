"""Per-robot observation vector for the shared ERL policy.

Every robot is described by the same 30-value vector, so one network can be
evolved and reused by all of them.  The vector is deliberately local and
normalised: nothing in it depends on the number of robots or on the size of the
map, which is what lets a policy trained with ten robots be dropped into a
twenty-robot simulation without retraining.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .fields import NEIGHBOUR_DELTAS, UNREACHABLE

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .fast_coordinator import FastPlanningCoordinator


OBS_POSITION_X = 0
OBS_POSITION_Y = 1
OBS_GOAL_DELTA_X = 2
OBS_GOAL_DELTA_Y = 3
OBS_GOAL_EUCLIDEAN = 4
OBS_GOAL_ROUTE = 5
OBS_BATTERY = 6
OBS_LOW_BATTERY = 7
OBS_EMERGENCY_BATTERY = 8
OBS_CHARGING = 9
OBS_SEEKING_CHARGE = 10
OBS_BLOCKED_UP = 11
OBS_BLOCKED_DOWN = 12
OBS_BLOCKED_LEFT = 13
OBS_BLOCKED_RIGHT = 14
OBS_ROBOT_UP = 15
OBS_ROBOT_DOWN = 16
OBS_ROBOT_LEFT = 17
OBS_ROBOT_RIGHT = 18
OBS_GRADIENT_UP = 19
OBS_GRADIENT_DOWN = 20
OBS_GRADIENT_LEFT = 21
OBS_GRADIENT_RIGHT = 22
OBS_NEAREST_ROBOT_X = 23
OBS_NEAREST_ROBOT_Y = 24
OBS_NEAREST_ROBOT_DISTANCE = 25
OBS_CONGESTION = 26
OBS_STATION_ROUTE = 27
OBS_EPISODE_PROGRESS = 28
OBS_COMPLETED = 29

OBSERVATION_SIZE = 30

#: Radius (Chebyshev) used for the local congestion count.
CONGESTION_RADIUS = 2
#: Range over which neighbour-robot offsets are normalised.
NEIGHBOUR_SCALE = 4.0

OBSERVATION_LABELS: tuple[str, ...] = (
    "position_x",
    "position_y",
    "goal_delta_x",
    "goal_delta_y",
    "goal_euclidean",
    "goal_route_distance",
    "battery",
    "low_battery",
    "emergency_battery",
    "charging",
    "seeking_charge",
    "blocked_up",
    "blocked_down",
    "blocked_left",
    "blocked_right",
    "robot_up",
    "robot_down",
    "robot_left",
    "robot_right",
    "gradient_up",
    "gradient_down",
    "gradient_left",
    "gradient_right",
    "nearest_robot_x",
    "nearest_robot_y",
    "nearest_robot_distance",
    "congestion",
    "station_route_distance",
    "episode_progress",
    "completed",
)


class ObservationBuilder:
    """Build the ``(robots, 30)`` observation matrix for one coordinator."""

    def __init__(
        self,
        coordinator: "FastPlanningCoordinator",
        max_episode_steps: int,
        progress_fn=None,
    ) -> None:
        if max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        self.coordinator = coordinator
        self.max_episode_steps = int(max_episode_steps)
        # In training, "episode progress" and "how long this robot has been on
        # its task" are the same thing, because a task lasts the episode.  A
        # continuously running warehouse breaks that tie, and without a hook the
        # feature would simply pin at 1.0 forever -- off-distribution for the
        # policy.  Callers can supply a per-robot progress function instead.
        self.progress_fn = progress_fn

    def build(self) -> np.ndarray:
        """Return a finite ``float32`` matrix clipped to ``[-1, 1]``."""
        coordinator = self.coordinator
        warehouse = coordinator.warehouse
        assert warehouse is not None
        states = coordinator.states
        robot_count = len(states)
        fields = coordinator.fields
        blocked = coordinator.planning_blocked_cells()

        width = warehouse.width
        height = warehouse.height
        scale_x = max(1.0, width - 1.0)
        scale_y = max(1.0, height - 1.0)
        route_scale = float(width + height)
        diagonal = float(np.hypot(width, height))

        positions = np.asarray([state.position for state in states], dtype=np.float32)
        occupied = {state.position for state in states}
        observation = np.zeros((robot_count, OBSERVATION_SIZE), dtype=np.float32)
        progress = min(1.0, coordinator.step_count / self.max_episode_steps)

        station_positions = [station.position for station in coordinator.stations]

        for index, state in enumerate(states):
            x, y = state.position
            goal_field = fields.field(state.goal)
            current_distance = int(goal_field[y, x])

            observation[index, OBS_POSITION_X] = x / scale_x
            observation[index, OBS_POSITION_Y] = y / scale_y
            observation[index, OBS_GOAL_DELTA_X] = (state.goal[0] - x) / scale_x
            observation[index, OBS_GOAL_DELTA_Y] = (state.goal[1] - y) / scale_y
            observation[index, OBS_GOAL_EUCLIDEAN] = min(1.0, state.distance_to_goal / diagonal)
            observation[index, OBS_GOAL_ROUTE] = (
                -1.0 if current_distance == UNREACHABLE else min(1.0, current_distance / route_scale)
            )
            observation[index, OBS_BATTERY] = state.battery_level / max(1e-6, state.max_battery)
            observation[index, OBS_LOW_BATTERY] = float(state.low_battery)
            observation[index, OBS_EMERGENCY_BATTERY] = float(state.emergency_battery)
            observation[index, OBS_CHARGING] = float(state.charging)
            observation[index, OBS_SEEKING_CHARGE] = float(state.seeking_charge or state.queued_for_charge)

            for direction, (dx, dy) in enumerate(NEIGHBOUR_DELTAS):
                neighbour = (x + dx, y + dy)
                in_bounds = 0 <= neighbour[0] < width and 0 <= neighbour[1] < height
                is_blocked = not in_bounds or neighbour in blocked
                observation[index, OBS_BLOCKED_UP + direction] = float(is_blocked)
                observation[index, OBS_ROBOT_UP + direction] = float(
                    not is_blocked and neighbour in occupied and neighbour != state.position
                )
                gradient = -1.0
                if in_bounds and not is_blocked and current_distance != UNREACHABLE:
                    neighbour_distance = int(goal_field[neighbour[1], neighbour[0]])
                    if neighbour_distance != UNREACHABLE:
                        gradient = float(np.clip(current_distance - neighbour_distance, -1.0, 1.0))
                observation[index, OBS_GRADIENT_UP + direction] = gradient

            observation[index, OBS_STATION_ROUTE] = self._nearest_station_distance(
                fields, station_positions, state.position, route_scale
            )
            if self.progress_fn is None:
                observation[index, OBS_EPISODE_PROGRESS] = progress
            else:
                observation[index, OBS_EPISODE_PROGRESS] = float(
                    np.clip(self.progress_fn(state.robot_id), 0.0, 1.0)
                )
            observation[index, OBS_COMPLETED] = float(state.completed)

        self._fill_neighbour_features(observation, positions)
        return np.clip(observation, -1.0, 1.0, out=observation)

    @staticmethod
    def _nearest_station_distance(fields, station_positions, position, route_scale: float) -> float:
        best = float("inf")
        for station_position in station_positions:
            distance = fields.distance(station_position, position)
            if distance < best:
                best = distance
        return -1.0 if best == float("inf") else min(1.0, best / route_scale)

    @staticmethod
    def _fill_neighbour_features(observation: np.ndarray, positions: np.ndarray) -> None:
        """Vectorised nearest-neighbour offset, distance, and congestion count."""
        robot_count = positions.shape[0]
        if robot_count == 0:
            return
        if robot_count == 1:
            observation[0, OBS_NEAREST_ROBOT_DISTANCE] = 1.0
            return
        offsets = positions[None, :, :] - positions[:, None, :]
        distances = np.linalg.norm(offsets, axis=2)
        np.fill_diagonal(distances, np.inf)
        nearest = np.argmin(distances, axis=1)
        rows = np.arange(robot_count)
        nearest_offsets = offsets[rows, nearest]
        nearest_distances = distances[rows, nearest]
        observation[:, OBS_NEAREST_ROBOT_X] = nearest_offsets[:, 0] / NEIGHBOUR_SCALE
        observation[:, OBS_NEAREST_ROBOT_Y] = nearest_offsets[:, 1] / NEIGHBOUR_SCALE
        observation[:, OBS_NEAREST_ROBOT_DISTANCE] = np.minimum(1.0, nearest_distances / NEIGHBOUR_SCALE)
        chebyshev = np.max(np.abs(offsets), axis=2)
        np.fill_diagonal(chebyshev, np.inf)
        observation[:, OBS_CONGESTION] = np.minimum(1.0, np.sum(chebyshev <= CONGESTION_RADIUS, axis=1) / 8.0)
