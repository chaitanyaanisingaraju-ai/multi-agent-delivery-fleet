"""Headless evaluation of dynamic obstacles and safe replanning."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.config import load_config
from warehouse_swarm.multi_robot import DynamicObstacleCoordinator


def main(robot_count: int, steps: int, seed: int) -> None:
    config = replace(
        load_config(ROOT / "configs" / "default_config.yaml"),
        dynamic_obstacles_enabled=True,
        dynamic_obstacle_count=4,
        initial_battery=80.0,
    )
    coordinator = DynamicObstacleCoordinator(config=config, robot_count=robot_count, max_steps=steps)
    coordinator.reset(seed=seed)
    for _ in range(steps):
        if coordinator.ended:
            break
        coordinator.step()
    metrics = coordinator.get_metrics()
    print(f"Robots: {metrics['total_robots']}")
    print(f"Tasks completed: {metrics['completed_tasks']}")
    print(f"Completion rate: {metrics['completion_rate']:.2%}")
    print(f"Steps: {metrics['total_steps']}")
    print(f"Conflicts: {metrics['total_conflicts']}")
    print(f"Collisions: {metrics['total_collisions']}")
    print(f"Obstacle movements: {metrics['obstacle_movements']}")
    print(f"Path invalidations: {metrics['path_invalidations']}")
    print(f"Replanning attempts: {metrics['replanning_attempts']}")
    print(f"Successful replans: {metrics['successful_replans']}")
    print(f"Failed replans: {metrics['failed_replans']}")
    print(f"Obstacle-blocked steps: {metrics['dynamic_obstacle_blocked_steps']}")
    print(f"Energy consumed: {metrics['total_energy_consumed']:.2f}")
    print(f"Energy delivered: {metrics['total_energy_charged']:.2f}")
    print(f"Stranded robots: {metrics['robots_unable_to_reach_station']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", type=int, default=10, choices=(10, 15, 20))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.robots, args.steps, args.seed)
