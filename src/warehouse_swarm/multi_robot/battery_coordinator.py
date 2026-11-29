"""Battery-aware extension of the Phase 4 multi-robot coordinator."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

import numpy as np

from ..config import SimulationConfig
from ..environment import Obstacle
from ..planning import astar
from ..utils.geometry import GridCell, cells_in_rectangle, manhattan
from .charging import ChargingManager, ChargingStation
from .coordinator import ACTION_STAY, MultiRobotCoordinator, MultiRobotStepResult


#: Battery level, as a fraction of capacity, below which a robot starts checking
#: whether it can still reach a charging station.
CHARGE_PLANNING_FRACTION = 0.75

#: Extra cells of slack allowed for detours and congestion on the way to a station.
CHARGE_SAFETY_CELLS = 10

#: How close a queued robot parks to its station while it waits its turn.
QUEUE_STAGING_DISTANCE = 4

#: Ticks a robot may hold a station reservation without arriving before it is
#: handed back to whoever is queued behind it.
RESERVATION_TIMEOUT = 90


class BatteryAwareMultiRobotCoordinator(MultiRobotCoordinator):
    """Coordinate safe movement, deterministic battery use, and five stations."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        robot_count: int = 10,
        max_steps: int | None = None,
    ) -> None:
        self._battery_ready = False
        self.stations: list[ChargingStation] = []
        self.charging_manager: ChargingManager | None = None
        self.config = config or SimulationConfig()
        self._create_stations()
        super().__init__(config=config, robot_count=robot_count, max_steps=max_steps)
        self._battery_ready = True
        self.reset(seed=self.config.random_seed)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        """Reset coordination and battery state using a deterministic seed."""
        if not self._battery_ready:
            result = super().reset(seed=seed, options=options)
            self._relocate_station_obstacles()
            return result
        result = super().reset(seed=seed, options=options)
        self._relocate_station_obstacles()
        self.charging_manager = ChargingManager(self.stations)
        for state in self.states:
            state.max_battery = self.config.max_battery
            state.battery_level = min(self.config.initial_battery, self.config.max_battery)
            state.energy_consumed = 0.0
            state.energy_charged = 0.0
            state.recently_topped_up = False
            self._update_battery_flags(state)
        return self._state_dicts(), self.get_metrics()

    def step(self, actions: dict[int, int] | Iterable[int] | None = None) -> MultiRobotStepResult:
        """Advance charging, autonomous energy decisions, safe movement, and metrics."""
        if self.ended:
            raise RuntimeError("step() called after the coordinator ended")
        assert self.charging_manager is not None
        self._update_charging()
        self._expire_stale_reservations()
        self._make_charging_decisions()
        action_map = self._prepare_actions(actions)
        result = super().step(action_map)
        self._apply_movement_energy()
        self._process_station_arrivals()
        for state in self.states:
            self._update_battery_flags(state)
        result.states = self._state_dicts()
        result.metrics = self.get_metrics()
        return result

    def get_station_states(self) -> list[dict[str, object]]:
        """Return serializable state for all charging stations."""
        assert self.charging_manager is not None
        return self.charging_manager.get_all_station_states()

    def request_station(self, robot_id: int) -> int | None:
        """Request a station for a robot, preserving deterministic queue order."""
        assert self.charging_manager is not None
        state = self._state(robot_id)
        if (
            state.assigned_station_id is None
            and state.charging_diagnostic in {"insufficient_energy", "no_reachable_station"}
            and self.step_count - state.last_station_request_step < 5
        ):
            return None
        already_assigned = state.assigned_station_id is not None
        if not already_assigned:
            self.metrics.charging_requests += 1
        reachable: list[tuple[int, int, float]] = []
        feasible: list[tuple[float, int]] = []
        if self.warehouse is not None:
            for station, distance in self._station_route_distances(state):
                energy_required = distance * self.config.movement_energy_cost + self.config.reserve_energy
                reachable.append((distance, station.station_id, energy_required))
                if state.battery_level >= energy_required:
                    queue_cost = len(station.queue) + int(station.reserved_robot_id is not None)
                    feasible.append((distance + 5.0 * queue_cost, station.station_id))
        if reachable:
            best_distance, _, best_energy = min(reachable)
            state.station_route_distance = best_distance
            state.station_energy_required = best_energy
        candidates = [station_id for _, station_id in sorted(feasible)]
        station_id = self.charging_manager.request_station(robot_id, self.step_count, candidates)
        if station_id is None:
            diagnostic = "insufficient_energy" if reachable and not feasible else "no_reachable_station"
            state.charging_diagnostic = diagnostic
            self.metrics.diagnostic_counts[diagnostic] = self.metrics.diagnostic_counts.get(diagnostic, 0) + 1
            if not state.unable_to_reach_station_recorded:
                state.unable_to_reach_station_recorded = True
                self.metrics.unable_to_reach_station += 1
            state.last_station_request_position = state.position
            state.last_station_request_step = self.step_count
            return None
        state.assigned_station_id = station_id
        state.reservation_step = self.step_count
        state.last_station_request_position = state.position
        state.last_station_request_step = self.step_count
        state.seeking_charge = station_id is not None
        state.charging_diagnostic = "queued" if state.queued_for_charge else "reserved"
        state.queued_for_charge = bool(
            station_id is not None and robot_id in self.charging_manager._station(station_id).queue
        )
        return station_id

    def _station_route_distances(self, state) -> list[tuple[ChargingStation, int]]:
        """Return ``(station, route distance)`` pairs for every reachable station.

        Isolated as a hook so planners that maintain precomputed distance fields
        can answer the same question without running A* once per station.
        """
        assert self.warehouse is not None
        occupied = {robot.current_cell for robot in self.robots if robot.robot_id != state.robot_id}
        blocked = self.planning_blocked_cells() | occupied
        distances: list[tuple[ChargingStation, int]] = []
        for station in self.stations:
            path = astar(state.position, station.position, self.warehouse.width, self.warehouse.height, blocked)
            if path is not None:
                distances.append((station, len(path) - 1))
        return distances

    def _goal_route_distance(self, state) -> float:
        """Return the route distance from a robot to its task goal, or ``inf``."""
        assert self.warehouse is not None
        path = astar(state.position, state.goal, self.warehouse.width, self.warehouse.height, self.planning_blocked_cells())
        return float(len(path) - 1) if path else float("inf")

    def _path_to_station(self, state, station: ChargingStation) -> list[GridCell] | None:
        """Return a route from a robot to its reserved station, or ``None``."""
        assert self.warehouse is not None
        occupied = {robot.current_cell for robot in self.robots if robot.robot_id != state.robot_id}
        return astar(
            state.position,
            station.position,
            self.warehouse.width,
            self.warehouse.height,
            self.planning_blocked_cells() | occupied,
        )

    def _relocate_station_obstacles(self) -> None:
        """Move generated obstacles away from station cells deterministically."""
        assert self.warehouse is not None
        station_cells = {station.position for station in self.stations}
        occupied = {robot.current_cell for robot in self.warehouse.robots}
        forbidden = set(self.warehouse.shelf_cells) | station_cells | occupied
        candidates = [
            (x, y)
            for y in range(1, self.warehouse.height - 1)
            for x in range(1, self.warehouse.width - 1)
            if (x, y) not in forbidden
        ]
        candidate_index = 0
        for index, obstacle in enumerate(self.warehouse.obstacles):
            if not obstacle.occupied_cells & station_cells:
                continue
            if candidate_index >= len(candidates):
                raise ValueError("No valid cell available to relocate an obstacle from a charging station")
            self.warehouse.obstacles[index] = Obstacle(obstacle.obstacle_id, candidates[candidate_index], obstacle.size)
            candidate_index += 1

    def _create_stations(self) -> None:
        """Place ``charging_station_count`` stations, spread across the floor.

        The four corners and the centre are taken first, which is where a real
        plan would put them, and any further stations are chosen by repeatedly
        taking the free aisle cell furthest from every station placed so far.
        That keeps the walk to a charger short from anywhere on the floor --
        which is what decides whether a robot can still reach one when its
        battery runs low -- and it works for any number of stations and any map.
        """
        count = int(self.config.charging_station_count)
        if count < 1:
            raise ValueError("charging_station_count must be at least one")
        width = self.config.warehouse.width
        height = self.config.warehouse.height

        shelf_cells: set[GridCell] = set()
        for rectangle in self.config.warehouse.shelf_rectangles:
            shelf_cells.update(cells_in_rectangle(*rectangle))

        free = [
            (x, y)
            for y in range(1, height - 1)
            for x in range(1, width - 1)
            if (x, y) not in shelf_cells
        ]
        if len(free) < count:
            raise ValueError(
                f"Warehouse has only {len(free)} free cells; cannot place {count} charging stations"
            )
        free_set = set(free)

        preferred = [
            (1, 1),
            (width - 2, 1),
            (1, height - 2),
            (width - 2, height - 2),
            (width // 2, height // 2),
        ]
        positions: list[GridCell] = []
        for cell in preferred:
            if len(positions) >= count:
                break
            if cell in free_set and cell not in positions:
                positions.append(cell)

        # Farthest-point sampling for the rest: each new station goes wherever
        # the current coverage is worst.
        remaining = [cell for cell in free if cell not in set(positions)]
        while len(positions) < count and remaining:
            best_cell = None
            best_distance = -1.0
            for cell in remaining:
                nearest = min(
                    (cell[0] - placed[0]) ** 2 + (cell[1] - placed[1]) ** 2 for placed in positions
                ) if positions else 0
                if nearest > best_distance:
                    best_distance = nearest
                    best_cell = cell
            positions.append(best_cell)
            remaining.remove(best_cell)

        self.stations = [
            ChargingStation(index, position, self.config.charging_station_capacity)
            for index, position in enumerate(positions)
        ]

    def _valid_cells(self) -> list[GridCell]:
        cells = super()._valid_cells()
        station_positions = {station.position for station in self.stations}
        return [cell for cell in cells if cell not in station_positions]

    def _make_charging_decisions(self) -> None:
        assert self.charging_manager is not None and self.warehouse is not None
        for state in self.states:
            if state.completed or state.charging:
                continue
            distance = self._goal_route_distance(state)
            depleted = state.battery_level <= self.config.low_battery_threshold
            if depleted:
                # Genuine depletion always warrants a station, and it ends any
                # suppression left over from an earlier top-up.
                state.recently_topped_up = False
            task_needs_more_energy = (
                state.battery_level < distance * self.config.movement_energy_cost + self.config.reserve_energy
            )
            if state.recently_topped_up:
                # This robot has just been filled to the maximum a station
                # delivers.  Its task may still need more energy than that, but
                # a second trip cannot supply it -- without this guard the robot
                # shuttles back to the station every step and never works.
                task_needs_more_energy = False
            # A station charges only up to ``charging_target``; a robot already at
            # or above that level would travel there, receive nothing, release the
            # station and immediately request it again.
            can_gain_energy = state.battery_level < state.max_battery * self.config.charging_target
            trigger = depleted or task_needs_more_energy or self._must_leave_for_charger(state)
            if trigger and can_gain_energy and state.assigned_station_id is None:
                self.request_station(state.robot_id)

    def _must_leave_for_charger(self, state) -> bool:
        """True once a robot can only just still reach a charging station.

        Waiting for the low-battery threshold is a trap: by the time a robot
        drops to it, the nearest station may be further away than the energy it
        has left, and the station request is then refused as infeasible --
        permanently. The robot keeps working until it is flat and is stranded
        for good, which is exactly how a fleet grinds to a halt over a long run.

        Leaving while the trip is still affordable is what makes autonomous
        charging actually autonomous.
        """
        # Only worth asking once a robot is meaningfully down; this keeps the
        # A* implementation of the distance hook off the hot path.
        if state.battery_level > state.max_battery * CHARGE_PLANNING_FRACTION:
            return False
        reach = self._nearest_station_distance(state)
        if reach == float("inf"):
            return False
        cost = self.config.movement_energy_cost
        needed = reach * cost + self.config.reserve_energy + CHARGE_SAFETY_CELLS * cost
        return state.battery_level <= needed

    def _nearest_station_distance(self, state) -> float:
        """Route distance to the closest station, ignoring other robots.

        Deliberately not occupancy-aware. Whether a robot can still afford to
        reach a charger is a property of the floor plan, not of where the
        traffic happens to be this tick -- and a measure that flickers with
        passing robots would make the decision to leave for a charger flicker
        with it. Subclasses override this with a field lookup.
        """
        assert self.warehouse is not None
        blocked = self.planning_blocked_cells()
        best = float("inf")
        for station in self.stations:
            path = astar(state.position, station.position, self.warehouse.width, self.warehouse.height, blocked)
            if path is not None:
                best = min(best, float(len(path) - 1))
        return best

    def _prepare_actions(self, actions: dict[int, int] | Iterable[int] | None) -> dict[int, int]:
        if actions is None:
            actions_map = self.get_astar_actions()
        elif isinstance(actions, dict):
            actions_map = dict(actions)
        else:
            actions_map = dict(enumerate(list(actions)))
        assert self.charging_manager is not None and self.warehouse is not None
        for state in self.states:
            if state.charging or state.completed:
                actions_map[state.robot_id] = ACTION_STAY
                continue
            if state.battery_level < self.config.movement_energy_cost:
                # A flat robot stops. Without this the energy model has no
                # teeth: movement cost is clamped to whatever charge remains, so
                # a robot at 0% would keep working forever and the whole point
                # of energy-aware planning would be decorative.
                actions_map[state.robot_id] = ACTION_STAY
                state.charging_diagnostic = "depleted"
                continue
            if state.assigned_station_id is not None:
                station = self.charging_manager._station(state.assigned_station_id)
                if station.reserved_robot_id != state.robot_id:
                    # Queued behind someone. Waiting on the spot would park the
                    # robot wherever it happened to be -- often mid-aisle, where
                    # it becomes a permanent obstacle for the whole fleet and
                    # slowly seizes the floor up. Instead it moves to a staging
                    # position near its station and holds there.
                    if manhattan(state.position, station.position) <= QUEUE_STAGING_DISTANCE:
                        actions_map[state.robot_id] = ACTION_STAY
                    else:
                        actions_map[state.robot_id] = self._action_for_path(
                            self._path_to_station(state, station)
                        )
                    continue
                path = self._path_to_station(state, station)
                actions_map[state.robot_id] = self._action_for_path(path)
                if path is None:
                    actions_map[state.robot_id] = ACTION_STAY
                    if not state.unable_to_reach_station_recorded:
                        state.unable_to_reach_station_recorded = True
                        self.metrics.unable_to_reach_station += 1
                elif state.battery_level < self.config.movement_energy_cost and state.position != station.position:
                    actions_map[state.robot_id] = ACTION_STAY
                    if not state.unable_to_reach_station_recorded:
                        state.unable_to_reach_station_recorded = True
                        self.metrics.unable_to_reach_station += 1
        return actions_map

    def _action_for_path(self, path: list[GridCell] | None) -> int:
        if not path or len(path) < 2:
            return ACTION_STAY
        delta = (path[1][0] - path[0][0], path[1][1] - path[0][1])
        for action, direction in self._action_deltas().items():
            if direction == delta:
                return action
        return ACTION_STAY

    @staticmethod
    def _action_deltas():
        from .coordinator import ACTION_DELTAS
        return ACTION_DELTAS

    def _apply_movement_energy(self) -> None:
        for state in self.states:
            state.battery_level = min(state.max_battery, max(0.0, state.battery_level))
            moved = state.position != state.previous_position
            cost = self.config.movement_energy_cost if moved else self.config.idle_energy_cost
            if state.charging:
                cost = 0.0
            actual_cost = min(max(0.0, cost), state.battery_level)
            state.battery_level = max(0.0, state.battery_level - actual_cost)
            state.energy_consumed += actual_cost
            self.metrics.total_energy_consumed += actual_cost
            state.battery_level = min(state.max_battery, max(0.0, state.battery_level))

    def _process_station_arrivals(self) -> None:
        assert self.charging_manager is not None
        for state in self.states:
            station_id = state.assigned_station_id
            if station_id is None or state.charging:
                continue
            station = self.charging_manager._station(station_id)
            if state.position == station.position and station.reserved_robot_id == state.robot_id:
                started = self.charging_manager.start_charging(state.robot_id, station_id, self.step_count)
                if started:
                    wait_started = self.charging_manager.wait_started.pop(state.robot_id, self.step_count)
                    self.metrics.total_charging_wait += self.step_count - wait_started
                    state.charging = True
                    state.queued_for_charge = False

    def _update_charging(self) -> None:
        assert self.charging_manager is not None
        for state in self.states:
            if not state.charging or state.assigned_station_id is None:
                continue
            station = self.charging_manager._station(state.assigned_station_id)
            target = state.max_battery * self.config.charging_target
            amount = min(self.config.charging_rate, max(0.0, target - state.battery_level))
            state.battery_level = min(state.max_battery, state.battery_level + amount)
            state.energy_charged += amount
            self.metrics.total_energy_charged += amount
            station.total_energy_delivered += amount
            if amount <= 0.0 or state.battery_level >= target:
                started = self.charging_manager.charging_started.get(state.robot_id)
                self.charging_manager.leave_station(state.robot_id, station.station_id)
                state.charging = False
                state.seeking_charge = False
                state.queued_for_charge = False
                state.assigned_station_id = None
                state.recently_topped_up = True
                self.metrics.completed_charging_sessions += 1
                if started is not None:
                    self.metrics.total_charging_duration += self.step_count - started

    def _expire_stale_reservations(self) -> None:
        """Release a reservation held by a robot that is never going to arrive.

        A station is reserved for one robot at a time, so a robot that reserves
        one and then cannot get there -- it went flat on the way, or is walled
        in -- holds that station forever and every robot queued behind it waits
        forever too. One stuck robot is enough to seize up the entire fleet, so
        a reservation that goes unused for too long is handed back.
        """
        assert self.charging_manager is not None
        for state in self.states:
            station_id = state.assigned_station_id
            if station_id is None or state.charging:
                state.reservation_step = self.step_count
                continue
            if self.step_count - state.reservation_step < RESERVATION_TIMEOUT:
                continue
            self.charging_manager.release_station(state.robot_id, station_id)
            state.assigned_station_id = None
            state.seeking_charge = False
            state.queued_for_charge = False
            state.charging_diagnostic = "reservation_expired"
            state.reservation_step = self.step_count
            self.metrics.diagnostic_counts["reservation_expired"] = (
                self.metrics.diagnostic_counts.get("reservation_expired", 0) + 1
            )

    def _update_battery_flags(self, state) -> None:
        was_emergency = state.emergency_battery
        state.low_battery = state.battery_level <= self.config.low_battery_threshold
        state.emergency_battery = state.battery_level <= self.config.emergency_battery_threshold
        if state.emergency_battery and not was_emergency:
            self.metrics.emergency_events += 1
        if state.assigned_station_id is not None and self.charging_manager is not None:
            station = self.charging_manager._station(state.assigned_station_id)
            state.queued_for_charge = state.robot_id in station.queue
            state.seeking_charge = not state.charging
