"""Launch the live warehouse operations console.

A continuously running simulation: robots take a new job as soon as they finish
one, you can inspect any robot's telemetry, and you can redirect any robot to
any shelf or dispatch bay while it runs. It ends when you close it.

Examples
--------
    py -3 scripts\\run_live.py
    py -3 scripts\\run_live.py --robots 16 --controller erl
    py -3 scripts\\run_live.py --robots 20 --battery 55 --tick-rate 6 --dynamic-obstacles
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.config import load_config
from warehouse_swarm.erl.policy import QNetwork
from warehouse_swarm.live.operations import LiveWarehouse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robots", type=int, default=12, help="Robots on the floor (8-24 works well)")
    parser.add_argument("--controller", choices=("erl", "astar"), default="erl")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "warehouse_erl.npz")
    parser.add_argument("--battery", type=float, default=85.0, help="Starting battery for every robot")
    parser.add_argument("--tick-rate", type=float, default=4.0, help="Simulation steps per second")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dynamic-obstacles", action="store_true")
    parser.add_argument("--width", type=int, default=None, help="Window width in pixels")
    parser.add_argument("--height", type=int, default=None, help="Window height in pixels")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.robots < 2:
        print("At least two robots are needed.")
        return 1

    config = replace(
        load_config(ROOT / "configs" / "default_config.yaml"),
        robot_count=args.robots,
        initial_battery=args.battery,
        random_seed=args.seed,
        dynamic_obstacles_enabled=args.dynamic_obstacles,
    )

    policy = None
    if args.controller == "erl":
        model_path = args.model if args.model.exists() else args.model.with_suffix(".npz")
        if model_path.exists():
            policy = QNetwork.load(model_path)
            print(f"Controller: ERL policy from {model_path}")
        else:
            print(f"No trained policy at {args.model}; falling back to the A* controller.")
            print("Train one with:  py -3 scripts\\train_erl.py")
    if policy is None:
        print("Controller: A* baseline")

    warehouse = LiveWarehouse(
        config=config,
        robot_count=args.robots,
        policy=policy,
        seed=args.seed,
        dynamic_obstacles_enabled=args.dynamic_obstacles,
    )

    print(f"Warehouse: {config.warehouse.width} x {config.warehouse.height}")
    print(f"Robots   : {args.robots}")
    print(f"Shelves  : {', '.join(location.name for location in warehouse.shelf_locations)}")
    print(f"Dispatch : {', '.join(location.name for location in warehouse.dispatch_locations)}")
    print(f"Stations : {', '.join(f'CS{station.station_id + 1}' for station in warehouse.stations)}")
    print("\nClose the window or press ESC to stop; the simulation runs until you do.")

    window = (args.width, args.height) if args.width and args.height else None
    from warehouse_swarm.live.app import run_console

    run_console(warehouse, tick_rate=args.tick_rate, window_size=window)
    summary = warehouse.fleet_summary()
    print(f"\nSession finished after {int(summary['ticks'])} ticks.")
    print(f"Tasks completed : {int(summary['tasks_completed'])}")
    print(f"Distance covered: {int(summary['distance'])} cells")
    print(f"Energy consumed : {summary['energy']:.0f} units")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
