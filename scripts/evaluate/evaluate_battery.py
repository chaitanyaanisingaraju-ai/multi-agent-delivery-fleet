"""Headless A* evaluation of the battery-aware multi-robot coordinator."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.config import load_config
from warehouse_swarm.multi_robot import BatteryAwareMultiRobotCoordinator


def evaluate(robot_count: int, steps: int, seed: int, initial_battery: float, output: Path | None, mode: str) -> dict[str, object]:
    config = load_config(ROOT / "configs" / "default_config.yaml")
    config = replace(config, initial_battery=initial_battery)
    coordinator = BatteryAwareMultiRobotCoordinator(config=config, robot_count=robot_count, max_steps=steps)
    coordinator.reset(seed=seed)
    for _ in range(steps):
        if coordinator.ended:
            break
        coordinator.step()
    metrics = coordinator.get_metrics()
    print(f"Mode: {mode}")
    print(f"Robot count: {metrics['total_robots']}")
    print(f"Steps: {metrics['total_steps']}")
    print(f"Completed tasks: {metrics['completed_tasks']}")
    print(f"Completion rate: {metrics['completion_rate']:.2%}")
    print(f"Total energy consumed: {metrics['total_energy_consumed']:.2f}")
    print(f"Total energy charged: {metrics['total_energy_charged']:.2f}")
    print(f"Charging requests: {metrics['charging_requests']}")
    print(f"Successful charging sessions: {metrics['completed_charging_sessions']}")
    print(f"Average battery: {metrics['average_battery']:.2f}")
    print(f"Minimum battery: {metrics['minimum_battery']:.2f}")
    print(f"Charging sessions: {metrics['completed_charging_sessions']}")
    print(f"Average charging wait: {metrics['average_charging_wait']:.2f}")
    print(f"Average charging duration: {metrics['average_charging_duration']:.2f}")
    print(f"Robots currently charging: {metrics['charging_robots']}")
    print(f"Robots queued: {metrics['queued_robots']}")
    print(f"Queued robots: {metrics['queued_robots']}")
    print(f"Emergency events: {metrics['emergency_events']}")
    print(f"Conflicts: {metrics['total_conflicts']}")
    print(f"Invalid movements: {metrics['total_invalid_movements']}")
    print(f"Collisions: {metrics['total_collisions']}")
    print(f"Stranded/unreachable robots: {metrics['robots_unable_to_reach_station']}")
    print(f"Charging diagnostics: {metrics['charging_diagnostics']}")
    print(f"Conflict-starved robots: {metrics['robots_with_conflict_starvation']}")
    print(f"Stranded robot reasons: {metrics['stranded_robot_reasons']}")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"metrics": metrics, "stations": coordinator.get_station_states()}
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved results to {output}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", type=int, default=10)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--initial-battery", type=float, default=None)
    parser.add_argument("--mode", choices=("stress", "operational"), default="stress")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.robots not in (10, 15, 20):
        parser.error("--robots must be 10, 15, or 20")
    steps = args.steps if args.steps is not None else (100 if args.mode == "stress" else 500)
    initial_battery = args.initial_battery if args.initial_battery is not None else (15.0 if args.mode == "stress" else 80.0)
    if steps <= 0 or initial_battery < 0:
        parser.error("--steps must be positive and --initial-battery cannot be negative")
    evaluate(args.robots, steps, args.seed, initial_battery, args.output, args.mode)
