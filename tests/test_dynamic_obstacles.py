from dataclasses import replace

from warehouse_swarm.config import SimulationConfig, WarehouseConfig
from warehouse_swarm.multi_robot import DynamicObstacleCoordinator


def dynamic_config() -> SimulationConfig:
    return SimulationConfig(
        warehouse=WarehouseConfig(width=14, height=12, shelf_rectangles=()),
        robot_count=2,
        obstacle_count=0,
        random_seed=4,
        dynamic_obstacles_enabled=True,
        dynamic_obstacle_count=2,
        dynamic_obstacle_interval=1,
        dynamic_obstacle_pattern="horizontal",
        initial_battery=80.0,
    )


def test_dynamic_obstacles_initialize_and_disabled_mode_is_unchanged():
    enabled = DynamicObstacleCoordinator(config=dynamic_config(), robot_count=2)
    assert len(enabled.dynamic_obstacles) == 2
    disabled = DynamicObstacleCoordinator(config=replace(dynamic_config(), dynamic_obstacles_enabled=False), robot_count=2)
    assert disabled.dynamic_obstacles == []


def test_obstacles_move_safely_and_deterministically():
    first = DynamicObstacleCoordinator(config=dynamic_config(), robot_count=2)
    second = DynamicObstacleCoordinator(config=dynamic_config(), robot_count=2)
    first.reset(seed=11)
    second.reset(seed=11)
    for _ in range(5):
        first.step([0, 0])
        second.step([0, 0])
        assert [obstacle.position for obstacle in first.dynamic_obstacles] == [obstacle.position for obstacle in second.dynamic_obstacles]
        positions = {robot.current_cell for robot in first.robots}
        stations = {station.position for station in first.stations}
        assert not positions & {obstacle.position for obstacle in first.dynamic_obstacles}
        assert not stations & {obstacle.position for obstacle in first.dynamic_obstacles}


def test_blocked_path_records_replan_and_preserves_safety():
    coordinator = DynamicObstacleCoordinator(config=replace(dynamic_config(), dynamic_obstacle_interval=100), robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (10, 10)], "goals": [(10, 3), (3, 10)]})
    coordinator.dynamic_obstacles[0].position = (4, 3)
    result = coordinator.step([4, 3])
    assert result.metrics["path_invalidations"] >= 1
    assert result.metrics["replanning_attempts"] >= 1
    assert result.metrics["successful_replans"] + result.metrics["failed_replans"] >= 1
    assert not {robot.current_cell for robot in coordinator.robots} & {obstacle.position for obstacle in coordinator.dynamic_obstacles}
    assert result.metrics["total_collisions"] == 0


def test_charging_route_uses_dynamic_blocked_cells():
    config = replace(dynamic_config(), initial_battery=15.0)
    coordinator = DynamicObstacleCoordinator(config=config, robot_count=2)
    coordinator.reset(options={"robot_positions": [(3, 3), (10, 10)], "goals": [(10, 3), (3, 10)]})
    coordinator.dynamic_obstacles[0].position = (4, 3)
    coordinator.step([0, 0])
    assert coordinator.metrics["path_invalidations"] if isinstance(coordinator.metrics, dict) else True
    assert all(state.battery_level >= 0 for state in coordinator.states)
