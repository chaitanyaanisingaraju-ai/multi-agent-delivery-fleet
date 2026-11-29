from dataclasses import replace

import numpy as np
import pytest

from warehouse_swarm.config import SimulationConfig, WarehouseConfig
from warehouse_swarm.environment import RobotStatus
from warehouse_swarm.multi_robot import MultiRobotCoordinator


def make_config() -> SimulationConfig:
    return SimulationConfig(
        warehouse=WarehouseConfig(width=14, height=12, shelf_rectangles=()),
        obstacle_count=0,
        robot_count=10,
        random_seed=5,
    )


def fixed_positions(count: int) -> list[tuple[int, int]]:
    return [(1 + index % 10, 1 + index // 10) for index in range(count)]


def fixed_goals(count: int) -> list[tuple[int, int]]:
    return [(1 + index % 10, 8 + index // 10) for index in range(count)]


def make_coordinator(count: int = 10) -> MultiRobotCoordinator:
    return MultiRobotCoordinator(make_config(), robot_count=count)


def test_coordinator_import_and_supported_counts():
    for count in (10, 15, 20):
        coordinator = make_coordinator(count)
        assert len(coordinator.robots) == count
        assert len(coordinator.states) == count
        assert len({state.robot_id for state in coordinator.states}) == count


def test_invalid_robot_count_rejected():
    with pytest.raises(ValueError):
        MultiRobotCoordinator(make_config(), robot_count=0)
    with pytest.raises(ValueError):
        MultiRobotCoordinator(make_config(), robot_count=-1)


def test_positions_goals_and_seeded_reset_are_deterministic():
    coordinator = make_coordinator()
    first_positions = [state.position for state in coordinator.states]
    first_goals = [state.goal for state in coordinator.states]
    coordinator.reset(seed=22)
    second_positions = [state.position for state in coordinator.states]
    second_goals = [state.goal for state in coordinator.states]
    coordinator.reset(seed=22)
    assert second_positions == [state.position for state in coordinator.states]
    assert second_goals == [state.goal for state in coordinator.states]
    assert len(set(first_positions)) == 10
    assert len(set(first_goals)) == 10
    assert not set(first_positions) & set(coordinator.warehouse.blocked_cells)
    assert not set(first_goals) & set(coordinator.warehouse.blocked_cells)


def test_all_actions_and_action_validation():
    coordinator = make_coordinator()
    coordinator.reset(options={"robot_positions": fixed_positions(10), "goals": fixed_goals(10)})
    result = coordinator.step([0, 1, 2, 3, 4] * 2)
    assert result.step == 1
    assert len(result.states) == 10
    with pytest.raises(ValueError):
        coordinator.step([0] * 9)
    with pytest.raises(ValueError):
        coordinator.step([0] * 9 + [5])
    with pytest.raises(ValueError):
        coordinator.step({robot_id: 0 for robot_id in range(9)})


def test_boundary_and_obstacle_moves_are_rejected():
    coordinator = make_coordinator()
    coordinator.reset(options={"robot_positions": fixed_positions(10), "goals": fixed_goals(10)})
    before = coordinator.states[0].position
    result = coordinator.step({robot_id: 0 for robot_id in range(10)})
    assert coordinator.states[0].position == before
    assert result.metrics["total_invalid_movements"] == 0
    coordinator.warehouse.shelf_cells.add((2, 1))
    coordinator.step({0: 4, **{robot_id: 0 for robot_id in range(1, 10)}})
    assert coordinator.states[0].position == before
    assert coordinator.metrics.total_invalid_movements == 2


def test_same_destination_lowest_id_wins():
    coordinator = make_coordinator(2)
    coordinator.reset(options={"robot_positions": [(2, 2), (2, 4)], "goals": [(10, 2), (10, 4)]})
    result = coordinator.step({0: 2, 1: 1})
    assert coordinator.states[0].position == (2, 3)
    assert coordinator.states[1].position == (2, 4)
    assert result.conflicts == [(0, 1)]
    assert result.metrics["total_conflicts"] == 1


def test_position_swap_is_rejected_without_overlap():
    coordinator = make_coordinator(2)
    coordinator.reset(options={"robot_positions": [(2, 2), (3, 2)], "goals": [(10, 2), (10, 3)]})
    result = coordinator.step({0: 4, 1: 3})
    assert [state.position for state in coordinator.states] == [(2, 2), (3, 2)]
    assert result.conflicts == [(0, 1)]
    assert len({state.position for state in coordinator.states}) == 2


def test_goal_completion_is_recorded_once_and_assign_goal_resets_it():
    coordinator = make_coordinator(2)
    coordinator.reset(options={"robot_positions": [(2, 2), (5, 5)], "goals": [(2, 3), (5, 6)]})
    result = coordinator.step({0: 2, 1: 0})
    assert coordinator.states[0].completed
    assert coordinator.states[0].status is RobotStatus.COMPLETED
    assert result.metrics["completed_tasks"] == 1
    coordinator.step({0: 0, 1: 0})
    assert coordinator.metrics.completed_robots == 1
    task = coordinator.assign_goal(0, (2, 4))
    assert task.destination == (2, 4)
    assert not coordinator.states[0].completed
    with pytest.raises(KeyError):
        coordinator.assign_goal(99, (2, 4))
    with pytest.raises(ValueError):
        coordinator.assign_goal(0, (0, 0))


def test_metrics_and_astar_actions_are_available():
    coordinator = make_coordinator()
    actions = coordinator.get_astar_actions()
    assert set(actions) == set(range(10))
    result = coordinator.step(actions)
    metrics = coordinator.get_metrics()
    assert metrics["total_steps"] == 1
    assert metrics["total_robots"] == 10
    assert isinstance(result.states, list)
    assert all("distance_to_goal" in state for state in result.states)
