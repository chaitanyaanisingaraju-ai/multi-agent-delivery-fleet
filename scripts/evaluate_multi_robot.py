"""Run a headless multi-robot coordinator smoke evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.multi_robot import MultiRobotCoordinator


def main(robot_count: int, steps: int, seed: int, controller: str) -> None:
    coordinator = MultiRobotCoordinator(robot_count=robot_count)
    coordinator.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        actions = (
            coordinator.get_astar_actions()
            if controller == "astar"
            else {robot_id: int(rng.integers(5)) for robot_id in range(robot_count)}
        )
        result = coordinator.step(actions)
        if result.all_goals_completed:
            break
    metrics = coordinator.get_metrics()
    print(f"Robot count: {metrics['total_robots']}")
    print(f"Steps: {metrics['total_steps']}")
    print(f"Completed tasks: {metrics['completed_tasks']}")
    print(f"Completion rate: {metrics['completion_rate']:.2%}")
    print(f"Total distance: {metrics['total_distance']:.1f}")
    print(f"Conflicts: {metrics['total_conflicts']}")
    print(f"Invalid movements: {metrics['total_invalid_movements']}")
    print(f"Collisions: {metrics['total_collisions']}")
    print(f"Final active robots: {metrics['total_robots'] - metrics['completed_robots']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--controller", choices=("random", "astar"), default="astar")
    args = parser.parse_args()
    if args.robots <= 0 or args.steps <= 0:
        parser.error("--robots and --steps must be positive")
    main(args.robots, args.steps, args.seed, args.controller)
