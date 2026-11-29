"""A warehouse that never stops: continuous tasks, live stats, reassignment.

The training coordinator ends an episode once every robot has reached its goal.
An operations floor does not work like that -- a robot that finishes a job picks
up the next one.  ``LiveWarehouse`` keeps the same physics, conflict resolution,
battery model and charging logistics, and adds the things an operator needs:

* every robot always has a named job, assigned again the moment one completes;
* per-robot statistics that accumulate over the whole session rather than one
  episode;
* :meth:`reassign` so a person can redirect any robot at any time.

Redirecting a robot is not a special case in the simulation.  Its goal changes,
its route changes with it, and every other robot sees the new traffic through
the observations and the conflict resolver on the very next tick -- which is
precisely what makes the change visible on screen.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..config import SimulationConfig
from ..environment import RobotStatus
from ..erl.policy_coordinator import PolicyDrivenCoordinator
from ..utils.geometry import GridCell
from .shelves import Location, LocationKind, build_dispatch_locations, build_shelf_locations

#: How many events the on-screen log remembers.
EVENT_HISTORY = 200

#: Shortest route, in cells, that counts as a worthwhile job.
MINIMUM_JOB_DISTANCE = 8

#: Ticks a flat robot waits before a mobile power unit reaches it.
RECOVERY_DELAY = 35
#: A rescue tops a robot up to at most this fraction of capacity.
RECOVERY_CEILING = 0.45
#: Spare units handed over beyond what the trip to a station needs.
RECOVERY_MARGIN = 12.0


@dataclass
class RobotStats:
    """Everything worth showing about one robot, accumulated over the session."""

    robot_id: int
    distance_travelled: int = 0
    tasks_completed: int = 0
    energy_used: float = 0.0
    energy_charged: float = 0.0
    charge_sessions: int = 0
    conflicts: int = 0
    invalid_moves: int = 0
    idle_steps: int = 0
    moving_steps: int = 0
    rescues: int = 0
    stranded_since: int | None = None
    task_started_step: int = 0
    last_task_steps: int = 0
    best_task_steps: int | None = None
    total_task_steps: int = 0

    @property
    def average_task_steps(self) -> float:
        if self.tasks_completed == 0:
            return 0.0
        return self.total_task_steps / self.tasks_completed

    @property
    def utilisation(self) -> float:
        """Share of ticks spent actually moving rather than waiting."""
        total = self.moving_steps + self.idle_steps
        return self.moving_steps / total if total else 0.0


@dataclass
class TaskAssignment:
    """The job a robot is currently on."""

    location: Location
    goal: GridCell
    kind: str  # "Pick" or "Deliver"
    assigned_step: int
    manual: bool = False

    @property
    def label(self) -> str:
        return f"{self.kind} @ {self.location.name}"


@dataclass
class Event:
    """One line in the activity log."""

    step: int
    robot_id: int | None
    message: str
    severity: str = "info"  # info | good | warn | alert
    created_at: float = field(default_factory=time.time)


class LiveWarehouse(PolicyDrivenCoordinator):
    """Continuous-operation warehouse with named jobs and operator control."""

    def __init__(
        self,
        config: SimulationConfig | None = None,
        robot_count: int = 12,
        *,
        policy=None,
        seed: int = 7,
        **kwargs,
    ) -> None:
        # max_steps stays None: this simulation is not supposed to end.
        super().__init__(
            config=config,
            robot_count=robot_count,
            max_steps=None,
            policy=policy,
            observation_steps=400,
            seed=seed,
            **kwargs,
        )
        self.shelf_locations: list[Location] = []
        self.dispatch_locations: list[Location] = []
        self.locations_by_name: dict[str, Location] = {}
        self.assignments: dict[int, TaskAssignment] = {}
        self.stats: dict[int, RobotStats] = {}
        self.events: deque[Event] = deque(maxlen=EVENT_HISTORY)
        self.tasks_completed = 0
        self.rescues = 0
        self.started_at = time.time()
        self._rng = np.random.default_rng(seed)
        self._build_locations()
        self._bootstrap_tasks()
        # Feed the policy task age rather than episode age; see ObservationBuilder.
        self.builder.progress_fn = self._task_progress

    def _task_progress(self, robot_id: int) -> float:
        stats = self.stats.get(robot_id)
        if stats is None:
            return 0.0
        horizon = float(self.builder.max_episode_steps)
        return (self.step_count - stats.task_started_step) / horizon

    # --------------------------------------------------------------- setup

    def _build_locations(self) -> None:
        self.shelf_locations = build_shelf_locations(self.config, self._statically_valid_position)
        self.dispatch_locations = build_dispatch_locations(
            self.config, self._statically_valid_position, self.shelf_locations
        )
        self.locations_by_name = {
            location.name: location
            for location in self.shelf_locations + self.dispatch_locations
        }

    @property
    def all_locations(self) -> list[Location]:
        return self.shelf_locations + self.dispatch_locations

    def _bootstrap_tasks(self) -> None:
        self.stats = {state.robot_id: RobotStats(state.robot_id) for state in self.states}
        for state in self.states:
            self._assign_next_task(state.robot_id, announce=False)

    # ------------------------------------------------------- task assignment

    def _distance_from(self, origin: GridCell):
        """A cheap shortest-path distance function anchored at ``origin``."""
        def distance(target: GridCell) -> float:
            return self.fields.distance(target, origin)

        return distance

    def _choose_location(self, robot_id: int) -> tuple[Location, str]:
        """Alternate picking at a shelf with delivering to a dispatch bay.

        Candidates closer than :data:`MINIMUM_JOB_DISTANCE` are skipped: a job
        that is satisfied by standing still is not a job, and a floor full of
        them makes the throughput figure meaningless.
        """
        current = self.assignments.get(robot_id)
        going_to_dispatch = current is not None and current.kind == "Pick"
        pool = self.dispatch_locations if going_to_dispatch else self.shelf_locations
        if not pool:
            pool = self.shelf_locations or self.dispatch_locations
        kind = "Deliver" if going_to_dispatch else "Pick"

        position = self.states[robot_id].position
        distance = self._distance_from(position)
        worthwhile = []
        for location in pool:
            if current is not None and location.name == current.location.name:
                continue
            reach = min((distance(point) for point in location.access_points), default=float("inf"))
            if MINIMUM_JOB_DISTANCE <= reach < float("inf"):
                worthwhile.append(location)
        candidates = worthwhile or [
            location for location in pool
            if current is None or location.name != current.location.name
        ] or pool
        return candidates[int(self._rng.integers(len(candidates)))], kind

    def _assign_next_task(self, robot_id: int, announce: bool = True) -> TaskAssignment | None:
        for _ in range(6):
            location, kind = self._choose_location(robot_id)
            assignment = self._apply_assignment(robot_id, location, kind, manual=False)
            if assignment is not None:
                if announce:
                    self.log(robot_id, f"new job: {assignment.label}", "info")
                return assignment
        return None

    def _apply_assignment(
        self,
        robot_id: int,
        location: Location,
        kind: str,
        manual: bool,
    ) -> TaskAssignment | None:
        """Send a robot to a named location, choosing a reachable access point."""
        state = self.states[robot_id]
        goal = location.nearest_access_point(state.position, self._distance_from(state.position))
        if goal is None or goal == state.position:
            # Standing on the only access point: nudge to a different one.
            alternatives = [point for point in location.access_points if point != state.position]
            if not alternatives:
                return None
            goal = alternatives[int(self._rng.integers(len(alternatives)))]
        try:
            self.assign_goal(robot_id, goal)
        except (ValueError, KeyError):
            return None
        assignment = TaskAssignment(
            location=location,
            goal=goal,
            kind=kind,
            assigned_step=self.step_count,
            manual=manual,
        )
        self.assignments[robot_id] = assignment
        stats = self.stats.get(robot_id)
        if stats is not None:
            stats.task_started_step = self.step_count
        return assignment

    def reassign(self, robot_id: int, location_name: str) -> TaskAssignment | None:
        """Operator override: send a robot to a named shelf or dispatch bay.

        Everything else follows automatically -- the robot replans from its
        current cell, and the other robots meet the new traffic through the
        usual observation and conflict-resolution path.
        """
        location = self.locations_by_name.get(location_name)
        if location is None:
            return None
        kind = "Deliver" if location.kind is LocationKind.DISPATCH else "Pick"
        assignment = self._apply_assignment(robot_id, location, kind, manual=True)
        if assignment is None:
            self.log(robot_id, f"cannot reach {location.description}", "warn")
            return None
        self.log(robot_id, f"redirected to {location.description}", "alert")
        return assignment

    # ----------------------------------------------------------------- step

    def step(self, actions: dict[int, int] | Iterable[int] | None = None):
        previous_positions = {state.robot_id: state.position for state in self.states}
        previous_charging = {state.robot_id: state.charging for state in self.states}
        previous_conflicts = {state.robot_id: state.conflicts for state in self.states}
        previous_invalid = {state.robot_id: state.invalid_movements for state in self.states}

        result = super().step(actions)

        for state in self.states:
            stats = self.stats[state.robot_id]
            moved = state.position != previous_positions[state.robot_id]
            stats.distance_travelled += int(moved)
            stats.moving_steps += int(moved)
            stats.idle_steps += int(not moved)
            stats.energy_used = state.energy_consumed
            stats.energy_charged = state.energy_charged
            stats.conflicts = state.conflicts
            stats.invalid_moves = state.invalid_movements
            if previous_charging[state.robot_id] and not state.charging:
                stats.charge_sessions += 1
                self.log(state.robot_id, "finished charging", "good")
            elif state.charging and not previous_charging[state.robot_id]:
                self.log(state.robot_id, "started charging", "info")
            if state.conflicts > previous_conflicts[state.robot_id]:
                pass  # counted above; too frequent to log individually
            if state.invalid_movements > previous_invalid[state.robot_id]:
                pass

        self._recover_stranded_robots()
        self._handle_completions()
        return result

    def _recover_stranded_robots(self) -> None:
        """Send a mobile power unit to any robot that has gone flat.

        A robot with an empty battery cannot move, and one that stops in an
        aisle is not merely idle -- it is a wall. Other robots queue behind it,
        the aisle stops carrying traffic, and a floor that should run for hours
        seizes up within a few hundred ticks. Measured on a 12-robot floor,
        three dead robots in the arteries left the rest idle 85% of the time.

        Warehouses solve this with people: someone walks over with a battery
        pack. That is modelled here explicitly rather than by quietly letting
        flat robots keep driving, and every rescue is logged and counted, so the
        energy model stays honest and the cost of poor charging decisions stays
        visible.
        """
        threshold = self.config.movement_energy_cost
        for state in self.states:
            stats = self.stats[state.robot_id]
            if state.battery_level >= threshold or state.charging:
                stats.stranded_since = None
                continue
            if stats.stranded_since is None:
                stats.stranded_since = self.step_count
                self.log(state.robot_id, "battery empty - stranded", "alert")
                continue
            if self.step_count - stats.stranded_since < RECOVERY_DELAY:
                continue
            # Enough charge to reach a station under its own power, no more.
            reach = self._nearest_station_distance(state)
            needed = self.config.reserve_energy + (
                reach * self.config.movement_energy_cost if reach != float("inf") else 0.0
            )
            target = min(state.max_battery * RECOVERY_CEILING, needed + RECOVERY_MARGIN)
            delivered = max(0.0, target - state.battery_level)
            state.battery_level = min(state.max_battery, state.battery_level + delivered)
            state.energy_charged += delivered
            state.charging_diagnostic = "recovered"
            stats.stranded_since = None
            stats.rescues += 1
            stats.energy_charged = state.energy_charged
            self.rescues += 1
            self.metrics.total_energy_charged += delivered
            self.log(state.robot_id, f"mobile power unit: +{delivered:.0f} units", "warn")

    def _handle_completions(self) -> None:
        """Hand a finished robot its next job straight away."""
        for state in self.states:
            if not state.completed:
                continue
            stats = self.stats[state.robot_id]
            assignment = self.assignments.get(state.robot_id)
            duration = max(1, self.step_count - stats.task_started_step)
            stats.tasks_completed += 1
            stats.last_task_steps = duration
            stats.total_task_steps += duration
            if stats.best_task_steps is None or duration < stats.best_task_steps:
                stats.best_task_steps = duration
            self.tasks_completed += 1
            if assignment is not None:
                verb = "picked at" if assignment.kind == "Pick" else "delivered to"
                self.log(state.robot_id, f"{verb} {assignment.location.name} ({duration} ticks)", "good")
            self._assign_next_task(state.robot_id, announce=False)
        # assign_goal clears the completion flags, so the floor never "ends".
        self.ended = False

    # ------------------------------------------------------------- reporting

    def log(self, robot_id: int | None, message: str, severity: str = "info") -> None:
        self.events.append(Event(self.step_count, robot_id, message, severity))

    def assignment_label(self, robot_id: int) -> str:
        assignment = self.assignments.get(robot_id)
        return assignment.label if assignment else "idle"

    def robot_status_text(self, robot_id: int) -> tuple[str, str]:
        """A short status word plus a severity, for the status pill."""
        state = self.states[robot_id]
        if state.charging:
            return "Charging", "charging"
        if state.battery_level < self.config.movement_energy_cost:
            return "Stranded", "alert"
        if state.queued_for_charge:
            return "Queued", "warn"
        if state.seeking_charge or state.assigned_station_id is not None:
            return "To charger", "warn"
        if state.emergency_battery:
            return "Critical", "alert"
        if state.status in (RobotStatus.BLOCKED, RobotStatus.WAITING):
            return "Waiting", "warn"
        if state.low_battery:
            return "Low battery", "warn"
        if state.position == state.goal:
            return "Arrived", "good"
        return "En route", "good"

    def route_preview(self, robot_id: int, limit: int = 220) -> list[GridCell]:
        """The cells a robot would walk next, for drawing its route.

        This follows the same distance field the robot itself descends, so what
        is drawn is what it intends to do rather than a separate guess.
        """
        state = self.states[robot_id]
        target = state.goal
        if state.assigned_station_id is not None and self.charging_manager is not None:
            target = self.charging_manager._station(state.assigned_station_id).position
        blocked = self.planning_blocked_cells()
        route: list[GridCell] = [state.position]
        cell = state.position
        for _ in range(limit):
            if cell == target:
                break
            following = self.fields.descend(target, cell, forbidden=blocked)
            if following is None:
                break
            route.append(following)
            cell = following
        return route

    def fleet_summary(self) -> dict[str, float]:
        """Headline numbers for the top bar.

        Throughput is measured in *simulated* minutes, not wall-clock ones, so
        it describes the warehouse rather than the playback speed -- pausing or
        dragging the speed slider leaves the figure unchanged.
        """
        states = self.states
        elapsed = max(1e-6, time.time() - self.started_at)
        simulated_minutes = max(1e-6, self.step_count * self.config.step_duration / 60.0)
        batteries = [state.battery_level for state in states]
        return {
            "robots": len(states),
            "tasks_completed": self.tasks_completed,
            "tasks_per_minute": self.tasks_completed / simulated_minutes,
            "simulated_minutes": simulated_minutes,
            "average_battery": float(np.mean(batteries)) if batteries else 0.0,
            "minimum_battery": float(np.min(batteries)) if batteries else 0.0,
            "charging": sum(state.charging for state in states),
            "queued": sum(state.queued_for_charge for state in states),
            "waiting": sum(state.status in (RobotStatus.BLOCKED, RobotStatus.WAITING) for state in states),
            "low_battery": sum(state.low_battery for state in states),
            "distance": sum(stat.distance_travelled for stat in self.stats.values()),
            "energy": sum(stat.energy_used for stat in self.stats.values()),
            "rescues": self.rescues,
            "stranded": sum(1 for st in self.states if st.battery_level < self.config.movement_energy_cost),
            "ticks": self.step_count,
            "elapsed": elapsed,
        }
