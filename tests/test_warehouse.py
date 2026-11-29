from warehouse_swarm.config import SimulationConfig, WarehouseConfig
from warehouse_swarm.environment.warehouse import Warehouse
from warehouse_swarm.simulation.simulator import Simulation


def test_warehouse_reset_is_deterministic():
    config = SimulationConfig(warehouse=WarehouseConfig(width=10, height=8), robot_count=2, obstacle_count=1, random_seed=11)
    warehouse = Warehouse(config)
    first = [(tuple(robot.position), robot.robot_id) for robot in warehouse.robots]
    warehouse.reset()
    second = [(tuple(robot.position), robot.robot_id) for robot in warehouse.robots]
    assert first == second


def test_collision_detection_marks_close_robots():
    config = SimulationConfig(warehouse=WarehouseConfig(width=8, height=8), robot_count=2, obstacle_count=0, collision_distance=1.0)
    warehouse = Warehouse(config)
    warehouse.robots[0].position = warehouse.robots[1].position.copy()
    assert warehouse.detect_collisions() == 1
    assert all(robot.collision for robot in warehouse.robots)


def test_task_assignment_and_completion():
    config = SimulationConfig(warehouse=WarehouseConfig(width=12, height=10), robot_count=1, obstacle_count=0, robot_speed=10.0)
    simulation = Simulation(config)
    robot = simulation.warehouse.robots[0]
    task = simulation.assign_task(robot.robot_id, (1, 1))
    simulation.run_until_complete()
    assert task.status.value == "completed"
    assert simulation.metrics.completed_tasks == 2  # initial task plus explicit task
