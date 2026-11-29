"""Metrics for the multi-robot coordinator."""

from dataclasses import dataclass

import numpy as np

from .multi_robot_state import MultiRobotState


@dataclass
class MultiRobotMetrics:
    total_robots: int
    completed_robots: int = 0
    total_steps: int = 0
    total_distance: float = 0.0
    total_invalid_movements: int = 0
    total_blocked_movements: int = 0
    total_conflicts: int = 0
    total_collisions: int = 0
    total_energy_consumed: float = 0.0
    total_energy_charged: float = 0.0
    completed_charging_sessions: int = 0
    total_charging_wait: int = 0
    total_charging_duration: int = 0
    emergency_events: int = 0
    unable_to_reach_station: int = 0
    charging_requests: int = 0
    diagnostic_counts: dict[str, int] = None
    max_conflict_wait_steps: int = 0
    dynamic_obstacle_count: int = 0
    active_dynamic_obstacles: int = 0
    obstacle_movements: int = 0
    blocked_obstacle_moves: int = 0
    path_invalidations: int = 0
    replanning_attempts: int = 0
    successful_replans: int = 0
    failed_replans: int = 0
    dynamic_obstacle_blocked_steps: int = 0
    obstacle_waiting_steps: int = 0
    tasks_completed_after_replanning: int = 0

    def __post_init__(self) -> None:
        if self.diagnostic_counts is None:
            self.diagnostic_counts = {}

    def as_dict(self, states: list[MultiRobotState]) -> dict[str, object]:
        distances = [state.distance_to_goal for state in states]
        moving = sum(state.status.value == "moving" for state in states)
        waiting = sum(state.status.value == "waiting" for state in states)
        completed = sum(state.completed for state in states)
        self.completed_robots = completed
        return {
            "total_robots": self.total_robots,
            "completed_robots": completed,
            "completed_tasks": completed,
            "completion_rate": completed / self.total_robots if self.total_robots else 0.0,
            "total_steps": self.total_steps,
            "total_distance": self.total_distance,
            "average_distance_travelled_per_robot": self.total_distance / self.total_robots if self.total_robots else 0.0,
            "total_invalid_movements": self.total_invalid_movements,
            "total_blocked_movements": self.total_blocked_movements,
            "total_conflicts": self.total_conflicts,
            "total_collisions": self.total_collisions,
            "average_distance_to_goals": float(np.mean(distances)) if distances else 0.0,
            "moving_robots": moving,
            "waiting_robots": waiting,
            "completed_robots_current": completed,
            "all_goals_completed": completed == self.total_robots,
            "total_energy_consumed": self.total_energy_consumed,
            "total_energy_charged": self.total_energy_charged,
            "average_battery": float(np.mean([state.battery_level for state in states])) if states else 0.0,
            "minimum_battery": min((state.battery_level for state in states), default=0.0),
            "maximum_battery": max((state.battery_level for state in states), default=0.0),
            "low_battery_robots": sum(state.low_battery for state in states),
            "emergency_battery_robots": sum(state.emergency_battery for state in states),
            "seeking_charge_robots": sum(state.seeking_charge for state in states),
            "queued_robots": sum(state.queued_for_charge for state in states),
            "charging_robots": sum(state.charging for state in states),
            "completed_charging_sessions": self.completed_charging_sessions,
            "charging_station_utilization": sum(state.charging for state in states) / self.total_robots if self.total_robots else 0.0,
            "average_charging_wait": self.total_charging_wait / self.completed_charging_sessions if self.completed_charging_sessions else 0.0,
            "average_charging_duration": self.total_charging_duration / self.completed_charging_sessions if self.completed_charging_sessions else 0.0,
            "emergency_events": self.emergency_events,
            "robots_unable_to_reach_station": self.unable_to_reach_station,
            "charging_requests": self.charging_requests,
            "charging_diagnostics": dict(self.diagnostic_counts or {}),
            "maximum_conflict_wait_steps": max(self.max_conflict_wait_steps, max((state.conflict_wait_steps for state in states), default=0)),
            "robots_with_conflict_starvation": sum(state.conflict_wait_steps >= 10 for state in states),
            "stranded_robot_reasons": {
                str(state.robot_id): (
                    state.charging_diagnostic
                    if state.charging_diagnostic in {"insufficient_energy", "no_reachable_station"}
                    else "conflict_starvation"
                    if state.conflict_wait_steps >= 10
                    else "none"
                )
                for state in states
                if state.unable_to_reach_station_recorded or state.conflict_wait_steps >= 10 or not state.completed
            },
            "dynamic_obstacle_count": self.dynamic_obstacle_count,
            "active_dynamic_obstacles": self.active_dynamic_obstacles,
            "obstacle_movements": self.obstacle_movements,
            "blocked_obstacle_moves": self.blocked_obstacle_moves,
            "path_invalidations": self.path_invalidations,
            "replanning_attempts": self.replanning_attempts,
            "successful_replans": self.successful_replans,
            "failed_replans": self.failed_replans,
            "dynamic_obstacle_blocked_steps": self.dynamic_obstacle_blocked_steps,
            "average_replans_per_robot": self.successful_replans / self.total_robots if self.total_robots else 0.0,
            "obstacle_waiting_steps": self.obstacle_waiting_steps,
            "tasks_completed_after_replanning": self.tasks_completed_after_replanning,
        }
