"""Configuration loading and typed project settings."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class WarehouseConfig:
    width: int = 30
    height: int = 20
    shelf_rectangles: tuple[tuple[int, int, int, int], ...] = ()


@dataclass(frozen=True)
class SimulationConfig:
    warehouse: WarehouseConfig = field(default_factory=WarehouseConfig)
    robot_count: int = 5
    obstacle_count: int = 3
    task_count: int = 5
    cell_size: int = 32
    step_duration: float = 0.15
    max_steps: int = 2000
    random_seed: int = 7
    robot_speed: float = 5.0
    robot_radius: float = 0.32
    collision_distance: float = 0.7
    max_battery: float = 100.0
    initial_battery: float = 100.0
    movement_energy_cost: float = 1.0
    idle_energy_cost: float = 0.0
    charging_rate: float = 5.0
    low_battery_threshold: float = 25.0
    emergency_battery_threshold: float = 10.0
    reserve_energy: float = 10.0
    charging_target: float = 0.8
    charging_station_count: int = 5
    charging_station_capacity: int = 1
    dynamic_obstacles_enabled: bool = False
    dynamic_obstacle_count: int = 3
    dynamic_obstacle_interval: int = 5
    dynamic_obstacle_pattern: str = "horizontal"
    dynamic_obstacle_pause_at_boundary: bool = True
    render_fps: int = 5
    auto_reset: bool = False
    pause_on_completion: bool = True


def load_config(path: str | Path) -> SimulationConfig:
    """Load simulation settings from a YAML file."""
    with Path(path).open(encoding="utf-8") as config_file:
        raw: dict[str, Any] = yaml.safe_load(config_file) or {}

    warehouse_raw = raw.get("warehouse", {})
    simulation_raw = raw.get("simulation", {})
    robots_raw = raw.get("robots", {})
    charging_raw = raw.get("charging", {})
    shelves = tuple(tuple(int(value) for value in rectangle) for rectangle in warehouse_raw.get("shelf_rectangles", ()))
    warehouse = WarehouseConfig(
        width=int(warehouse_raw.get("width", 30)),
        height=int(warehouse_raw.get("height", 20)),
        shelf_rectangles=shelves,
    )
    return SimulationConfig(
        warehouse=warehouse,
        robot_count=int(simulation_raw.get("robot_count", 5)),
        obstacle_count=int(simulation_raw.get("obstacle_count", 3)),
        task_count=int(simulation_raw.get("task_count", 5)),
        cell_size=int(simulation_raw.get("cell_size", 32)),
        step_duration=float(simulation_raw.get("step_duration", 0.15)),
        max_steps=int(simulation_raw.get("max_steps", 2000)),
        random_seed=int(simulation_raw.get("random_seed", 7)),
        robot_speed=float(simulation_raw.get("robot_speed", 5.0)),
        robot_radius=float(robots_raw.get("radius", 0.32)),
        collision_distance=float(robots_raw.get("collision_distance", 0.7)),
        max_battery=float(robots_raw.get("max_battery", 100.0)),
        initial_battery=float(robots_raw.get("initial_battery", 100.0)),
        movement_energy_cost=float(robots_raw.get("movement_energy_cost", 1.0)),
        idle_energy_cost=float(robots_raw.get("idle_energy_cost", 0.0)),
        charging_rate=float(charging_raw.get("charging_rate", 5.0)),
        low_battery_threshold=float(charging_raw.get("low_battery_threshold", 25.0)),
        emergency_battery_threshold=float(charging_raw.get("emergency_battery_threshold", 10.0)),
        reserve_energy=float(charging_raw.get("reserve_energy", 10.0)),
        charging_target=float(charging_raw.get("charging_target", 0.8)),
        charging_station_count=int(charging_raw.get("station_count", 5)),
        charging_station_capacity=int(charging_raw.get("station_capacity", 1)),
        dynamic_obstacles_enabled=bool(simulation_raw.get("dynamic_obstacles_enabled", False)),
        dynamic_obstacle_count=int(simulation_raw.get("dynamic_obstacle_count", 3)),
        dynamic_obstacle_interval=int(simulation_raw.get("dynamic_obstacle_interval", 5)),
        dynamic_obstacle_pattern=str(simulation_raw.get("dynamic_obstacle_pattern", "horizontal")),
        dynamic_obstacle_pause_at_boundary=bool(simulation_raw.get("dynamic_obstacle_pause_at_boundary", True)),
        render_fps=int(simulation_raw.get("render_fps", 5)),
        auto_reset=bool(simulation_raw.get("auto_reset", False)),
        pause_on_completion=bool(simulation_raw.get("pause_on_completion", True)),
    )
