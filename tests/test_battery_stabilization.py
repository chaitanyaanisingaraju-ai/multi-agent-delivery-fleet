from dataclasses import replace

from warehouse_swarm.config import SimulationConfig, WarehouseConfig
from warehouse_swarm.multi_robot import BatteryAwareMultiRobotCoordinator


def config(**changes) -> SimulationConfig:
    base = SimulationConfig(
        warehouse=WarehouseConfig(width=14, height=12, shelf_rectangles=()),
        robot_count=2,
        obstacle_count=0,
        random_seed=4,
        initial_battery=15.0,
        movement_energy_cost=1.0,
        reserve_energy=10.0,
        low_battery_threshold=25.0,
        emergency_battery_threshold=10.0,
        charging_rate=10.0,
    )
    return replace(base, **changes)


def test_emergency_requests_before_battery_reaches_zero():
    coordinator = BatteryAwareMultiRobotCoordinator(config(initial_battery=6.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    coordinator.step({0: 4, 1: 0})
    state = coordinator.states[0]
    assert state.emergency_battery
    assert state.battery_level > 0.0
    assert state.charging_diagnostic in {"insufficient_energy", "queued", "reserved"}
    assert coordinator.metrics.charging_requests >= 1


def test_station_is_not_selected_when_route_exceeds_energy_and_reserve():
    coordinator = BatteryAwareMultiRobotCoordinator(config(initial_battery=5.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    coordinator.step({0: 0, 1: 0})
    state = coordinator.states[0]
    assert state.assigned_station_id is None
    assert state.charging_diagnostic == "insufficient_energy"
    assert state.station_energy_required is not None
    assert coordinator.metrics.diagnostic_counts["insufficient_energy"] >= 1


def test_conflict_wait_is_fair_and_does_not_starve_robot():
    coordinator = BatteryAwareMultiRobotCoordinator(config(initial_battery=80.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(2, 2), (4, 2)], "goals": [(10, 2), (10, 4)]})
    coordinator.step({0: 4, 1: 3})
    coordinator.step({0: 3, 1: 3})
    metrics = coordinator.get_metrics()
    assert metrics["maximum_conflict_wait_steps"] >= 1
    assert metrics["robots_with_conflict_starvation"] == 0
    assert coordinator.states[1].position == (3, 2)
    assert coordinator.metrics.total_conflicts > 0


def test_operational_mode_completes_tasks():
    coordinator = BatteryAwareMultiRobotCoordinator(config(initial_battery=80.0), robot_count=2, max_steps=500)
    coordinator.reset(seed=12)
    for _ in range(500):
        if coordinator.ended:
            break
        coordinator.step()
    assert coordinator.metrics.completed_robots >= 1
    assert coordinator.metrics.total_energy_consumed > 0.0
