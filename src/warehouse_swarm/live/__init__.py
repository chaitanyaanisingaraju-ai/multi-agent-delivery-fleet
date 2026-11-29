"""Live warehouse operations console.

A continuously running, interactive view of the warehouse: named shelves and
dispatch bays, jobs that are reassigned the moment they complete, per-robot
telemetry, and operator control over where any robot goes next.
"""

from .operations import Event, LiveWarehouse, RobotStats, TaskAssignment
from .shelves import Location, LocationKind, build_dispatch_locations, build_shelf_locations

__all__ = [
    "Event",
    "LiveWarehouse",
    "Location",
    "LocationKind",
    "RobotStats",
    "TaskAssignment",
    "build_dispatch_locations",
    "build_shelf_locations",
]


def run_console(*args, **kwargs):
    """Start the console. Imported lazily so the package works without pygame."""
    from .app import run_console as _run_console

    return _run_console(*args, **kwargs)
