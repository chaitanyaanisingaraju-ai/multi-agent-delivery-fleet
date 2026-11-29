from dataclasses import replace

import pytest

from warehouse_swarm.config import SimulationConfig, WarehouseConfig
from warehouse_swarm.multi_robot import BatteryAwareMultiRobotCoordinator, ChargingManager, ChargingStation


def battery_config(initial: float = 50.0) -> SimulationConfig:
    return SimulationConfig(
        warehouse=WarehouseConfig(width=14, height=12, shelf_rectangles=()),
        robot_count=2,
        obstacle_count=0,
        random_seed=9,
        max_battery=100.0,
        initial_battery=initial,
        movement_energy_cost=2.0,
        idle_energy_cost=0.0,
        charging_rate=10.0,
        low_battery_threshold=20.0,
        emergency_battery_threshold=5.0,
        charging_target=0.8,
    )


def at_station(coordinator: BatteryAwareMultiRobotCoordinator, robot_id: int = 0) -> None:
    station = coordinator.stations[robot_id]
    state = coordinator.states[robot_id]
    state.position = station.position
    coordinator.robots[robot_id].position[:] = station.position
    coordinator.request_station(robot_id)


def test_battery_initializes_and_movement_consumes_energy():
    coordinator = BatteryAwareMultiRobotCoordinator(battery_config(), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    before = coordinator.states[0].battery_level
    coordinator.step({0: 4, 1: 0})
    assert coordinator.states[0].battery_level == before - 2.0
    assert coordinator.states[1].battery_level == before
    assert coordinator.states[0].energy_consumed == 2.0


def test_battery_bounds_and_threshold_flags():
    coordinator = BatteryAwareMultiRobotCoordinator(battery_config(initial=4.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    assert coordinator.states[0].emergency_battery
    coordinator.states[0].battery_level = -10.0
    coordinator.states[1].battery_level = 1000.0
    coordinator.step({0: 0, 1: 0})
    assert coordinator.states[0].battery_level >= 0.0
    assert coordinator.states[1].battery_level <= coordinator.states[1].max_battery


def test_five_valid_non_overlapping_stations():
    coordinator = BatteryAwareMultiRobotCoordinator(battery_config(), robot_count=2)
    positions = [station.position for station in coordinator.stations]
    assert len(coordinator.stations) == 5
    assert len(set(positions)) == 5
    assert all(coordinator.warehouse.in_bounds(position) for position in positions)
    assert not set(positions) & coordinator.warehouse.blocked_cells


def test_station_reservation_capacity_and_deterministic_queue():
    stations = [ChargingStation(0, (1, 1)), ChargingStation(1, (2, 2))]
    manager = ChargingManager(stations)
    assert manager.request_station(3) == 0
    assert manager.request_station(4) == 1
    assert manager.request_station(5) == 0
    assert manager.request_station(5) == 0
    assert stations[0].queue == [5]
    with pytest.raises(ValueError):
        manager.reserve_station(3, 1)
    assert manager.arrive_at_station(3, 0)
    manager.release_station(3, 0)
    assert stations[0].reserved_robot_id == 5


def test_charging_increases_battery_stops_at_target_and_releases_station():
    coordinator = BatteryAwareMultiRobotCoordinator(battery_config(initial=10.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    at_station(coordinator)
    coordinator.states[0].battery_level = 10.0
    coordinator.states[1].battery_level = 100.0
    coordinator.step({0: 0, 1: 0})
    assert coordinator.states[0].charging
    for _ in range(10):
        coordinator.step({0: 0, 1: 0})
    assert coordinator.states[0].battery_level == 80.0
    assert not coordinator.states[0].charging
    assert coordinator.states[0].assigned_station_id is None
    assert coordinator.metrics.completed_charging_sessions == 1
    assert coordinator.metrics.total_energy_charged > 0.0


def test_low_battery_robot_autonomously_requests_station_and_preserves_goal():
    coordinator = BatteryAwareMultiRobotCoordinator(battery_config(initial=15.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    original_goal = coordinator.states[0].goal
    coordinator.step({0: 0, 1: 0})
    assert coordinator.states[0].assigned_station_id is None
    assert coordinator.states[0].charging_diagnostic == "insufficient_energy"
    assert coordinator.states[0].goal == original_goal
    assert not coordinator.states[0].seeking_charge


def test_queued_robot_is_promoted_after_station_release():
    stations = [ChargingStation(0, (1, 1)), ChargingStation(1, (2, 2))]
    manager = ChargingManager(stations)
    manager.request_station(0)
    manager.arrive_at_station(0, 0)
    manager.request_station(1)
    manager.request_station(2)
    assert stations[0].queue == [2]
    manager.release_station(0, 0)
    assert stations[0].reserved_robot_id == 2
    assert stations[0].charging_robot_id is None


def test_charging_preserves_and_resumes_original_goal():
    coordinator = BatteryAwareMultiRobotCoordinator(battery_config(initial=10.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    original_goal = coordinator.states[0].goal
    at_station(coordinator)
    coordinator.states[0].battery_level = 10.0
    coordinator.step({0: 0, 1: 0})
    for _ in range(10):
        coordinator.step({0: 0, 1: 0})
    assert coordinator.states[0].goal == original_goal
    assert coordinator.states[0].assigned_station_id is None
    coordinator.step()
    assert coordinator.states[0].goal == original_goal


def test_insufficient_energy_is_reported_without_underflow():
    coordinator = BatteryAwareMultiRobotCoordinator(battery_config(initial=1.0), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (5, 5)], "goals": [(10, 3), (10, 5)]})
    coordinator.states[0].battery_level = 0.0
    coordinator.step()
    assert coordinator.states[0].battery_level == 0.0
    assert coordinator.metrics.unable_to_reach_station >= 1
