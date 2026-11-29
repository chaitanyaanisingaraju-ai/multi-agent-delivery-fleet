"""Charging stations and deterministic reservation/queue management."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..utils.geometry import GridCell


@dataclass
class ChargingStation:
    station_id: int
    position: GridCell
    capacity: int = 1
    reserved_robot_id: int | None = None
    charging_robot_id: int | None = None
    queue: list[int] = field(default_factory=list)
    total_sessions: int = 0
    total_energy_delivered: float = 0.0
    charging: bool = False

    @property
    def occupied_robot_ids(self) -> list[int]:
        ids = []
        if self.charging_robot_id is not None:
            ids.append(self.charging_robot_id)
        return ids


class ChargingManager:
    """Manage one-capacity station reservations, queues, and charging state."""

    def __init__(self, stations: list[ChargingStation]) -> None:
        if not stations:
            raise ValueError("At least one charging station is required")
        if any(station.capacity <= 0 for station in stations):
            raise ValueError("Charging station capacity must be positive")
        self.stations = stations
        self.robot_station: dict[int, int] = {}
        self.wait_started: dict[int, int] = {}
        self.charging_started: dict[int, int] = {}

    def request_station(
        self,
        robot_id: int,
        current_step: int = 0,
        candidate_station_ids: list[int] | None = None,
    ) -> int | None:
        """Reserve or queue a deterministic nearest station for a robot."""
        if robot_id in self.robot_station:
            return self.robot_station[robot_id]
        self.wait_started.setdefault(robot_id, current_step)
        candidates = self.stations if candidate_station_ids is None else [
            station for station in self.stations if station.station_id in candidate_station_ids
        ]
        if not candidates:
            return None
        available = [station for station in candidates if station.reserved_robot_id is None and not station.queue]
        if available:
            station = min(available, key=lambda item: candidate_station_ids.index(item.station_id) if candidate_station_ids else item.station_id)
            return self.reserve_station(robot_id, station.station_id)
        station = min(candidates, key=lambda item: (len(item.queue), candidate_station_ids.index(item.station_id) if candidate_station_ids else item.station_id))
        if robot_id not in station.queue:
            station.queue.append(robot_id)
            self.wait_started.setdefault(robot_id, current_step)
        self.robot_station[robot_id] = station.station_id
        return station.station_id

    def reserve_station(self, robot_id: int, station_id: int) -> int:
        station = self._station(station_id)
        existing = self.robot_station.get(robot_id)
        if existing is not None and existing != station_id:
            raise ValueError(f"Robot {robot_id} already has station {existing}")
        if station.reserved_robot_id not in (None, robot_id):
            if robot_id not in station.queue:
                station.queue.append(robot_id)
            self.robot_station[robot_id] = station_id
            return station_id
        station.reserved_robot_id = robot_id
        self.robot_station[robot_id] = station_id
        if robot_id in station.queue:
            station.queue.remove(robot_id)
        return station_id

    def release_station(self, robot_id: int, station_id: int) -> None:
        station = self._station(station_id)
        if station.charging_robot_id == robot_id:
            station.charging_robot_id = None
            station.charging = False
        if station.reserved_robot_id == robot_id:
            station.reserved_robot_id = None
        if robot_id in station.queue:
            station.queue.remove(robot_id)
        self.robot_station.pop(robot_id, None)
        self.charging_started.pop(robot_id, None)
        self._promote_next(station)

    def arrive_at_station(self, robot_id: int, station_id: int, step: int = 0) -> bool:
        station = self._station(station_id)
        if station.reserved_robot_id != robot_id:
            return False
        if station.charging_robot_id is None:
            station.charging_robot_id = robot_id
            station.charging = True
            station.total_sessions += 1
            self.charging_started[robot_id] = step
            return True
        return station.charging_robot_id == robot_id

    def start_charging(self, robot_id: int, station_id: int, step: int = 0) -> bool:
        return self.arrive_at_station(robot_id, station_id, step)

    def update_charging(self) -> None:
        return None

    def leave_station(self, robot_id: int, station_id: int) -> None:
        self.release_station(robot_id, station_id)

    def get_station_state(self, station_id: int) -> dict[str, object]:
        station = self._station(station_id)
        return {
            "station_id": station.station_id,
            "position": station.position,
            "capacity": station.capacity,
            "occupied_robot_ids": station.occupied_robot_ids,
            "reserved_robot_id": station.reserved_robot_id,
            "charging_robot_id": station.charging_robot_id,
            "queue": list(station.queue),
            "charging": station.charging,
            "total_sessions": station.total_sessions,
            "total_energy_delivered": station.total_energy_delivered,
        }

    def get_all_station_states(self) -> list[dict[str, object]]:
        return [self.get_station_state(station.station_id) for station in self.stations]

    def _promote_next(self, station: ChargingStation) -> None:
        if station.reserved_robot_id is None and station.queue:
            station.reserved_robot_id = station.queue.pop(0)

    def _station(self, station_id: int) -> ChargingStation:
        try:
            return next(station for station in self.stations if station.station_id == station_id)
        except StopIteration as error:
            raise KeyError(f"Unknown charging station ID: {station_id}") from error
