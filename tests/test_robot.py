import numpy as np

from warehouse_swarm.environment.robot import Robot, RobotStatus


def test_robot_initialization_and_destination_assignment():
    robot = Robot(3, np.array([1.0, 1.0]))
    robot.assign_destination((3, 1), [(1, 1), (2, 1), (3, 1)])
    assert robot.robot_id == 3
    assert robot.status is RobotStatus.MOVING
    assert robot.destination == (3, 1)
    assert robot.path == [(2, 1), (3, 1)]


def test_robot_movement_and_completion():
    robot = Robot(0, np.array([0.0, 0.0]), speed=2.0)
    robot.assign_destination((1, 0), [(0, 0), (1, 0)])
    robot.update(0.5)
    assert np.allclose(robot.position, [1.0, 0.0])
    assert robot.status is RobotStatus.COMPLETED
    assert robot.path_history[-1] == (1.0, 0.0)


def test_robot_reset_clears_state():
    robot = Robot(0, np.array([0.0, 0.0]))
    robot.assign_destination((1, 0), [(0, 0), (1, 0)])
    robot.reset((2, 2))
    assert robot.status is RobotStatus.IDLE
    assert robot.destination is None
    assert robot.path == []
