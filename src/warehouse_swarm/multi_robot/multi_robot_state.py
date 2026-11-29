"""Serializable state views for coordinated robots."""

from dataclasses import dataclass

from ..environment.robot import RobotStatus
from ..utils.geometry import GridCell


@dataclass
class MultiRobotState:
    """Mutable coordination state associated with one existing ``Robot``."""

    robot_id: int
    position: GridCell
    goal: GridCell
    status: RobotStatus = RobotStatus.IDLE
    previous_position: GridCell | None = None
    current_action: int = 0
    distance_to_goal: float = 0.0
    completed: bool = False
    blocked_movements: int = 0
    invalid_movements: int = 0
    conflicts: int = 0
    collisions: int = 0
    max_battery: float = 100.0
    battery_level: float = 100.0
    energy_consumed: float = 0.0
    energy_charged: float = 0.0
    low_battery: bool = False
    emergency_battery: bool = False
    charging: bool = False
    seeking_charge: bool = False
    queued_for_charge: bool = False
    assigned_station_id: int | None = None
    unable_to_reach_station_recorded: bool = False
    station_route_distance: int | None = None
    station_energy_required: float | None = None
    charging_diagnostic: str | None = None
    recently_topped_up: bool = False
    reservation_step: int = 0
    conflict_wait_steps: int = 0
    last_block_reason: str | None = None
    last_station_request_position: GridCell | None = None
    last_station_request_step: int = -10

    def to_dict(self) -> dict[str, object]:
        return {
            "robot_id": self.robot_id,
            "position": self.position,
            "goal": self.goal,
            "status": self.status.value,
            "previous_position": self.previous_position,
            "current_action": self.current_action,
            "distance_to_goal": self.distance_to_goal,
            "completed": self.completed,
            "blocked_movements": self.blocked_movements,
            "invalid_movements": self.invalid_movements,
            "conflicts": self.conflicts,
            "collisions": self.collisions,
            "max_battery": self.max_battery,
            "battery_level": self.battery_level,
            "battery_percentage": self.battery_level / self.max_battery if self.max_battery else 0.0,
            "energy_consumed": self.energy_consumed,
            "energy_charged": self.energy_charged,
            "low_battery": self.low_battery,
            "emergency_battery": self.emergency_battery,
            "charging": self.charging,
            "seeking_charge": self.seeking_charge,
            "queued_for_charge": self.queued_for_charge,
            "assigned_station_id": self.assigned_station_id,
            "unable_to_reach_station_recorded": self.unable_to_reach_station_recorded,
            "station_route_distance": self.station_route_distance,
            "station_energy_required": self.station_energy_required,
            "charging_diagnostic": self.charging_diagnostic,
            "recently_topped_up": self.recently_topped_up,
            "reservation_step": self.reservation_step,
            "conflict_wait_steps": self.conflict_wait_steps,
            "last_block_reason": self.last_block_reason,
            "last_station_request_position": self.last_station_request_position,
            "last_station_request_step": self.last_station_request_step,
        }
