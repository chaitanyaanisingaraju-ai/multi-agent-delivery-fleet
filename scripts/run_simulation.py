"""Run the interactive warehouse simulator.

The visualisation is identical whichever controller drives the robots; only the
source of their movement decisions changes.

    py -3 scripts\\run_simulation.py                                  # A* baseline
    py -3 scripts\\run_simulation.py --controller erl --model models\\warehouse_erl.npz
"""

from pathlib import Path
import sys
import argparse
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.config import WarehouseConfig, load_config
from warehouse_swarm.erl.policy_coordinator import PolicyDrivenCoordinator
from warehouse_swarm.multi_robot import DynamicObstacleCoordinator
from warehouse_swarm.simulation.renderer import Renderer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robots", type=int, choices=(10, 15, 20), default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--dynamic-obstacles", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--controller",
        choices=("astar", "erl"),
        default="astar",
        help="Movement policy: the original A* planner, or a trained ERL policy",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "warehouse_erl.npz",
        help="Trained policy archive, used when --controller erl",
    )
    parser.add_argument("--battery", type=float, default=None, help="Initial battery level for every robot")
    parser.add_argument(
        "--exploration",
        type=float,
        default=0.0,
        help="Random action rate for the ERL controller; 0 means fully greedy",
    )
    args = parser.parse_args()
    config = load_config(ROOT / "configs" / "default_config.yaml")
    warehouse = config.warehouse
    if args.width is not None or args.height is not None:
        warehouse = WarehouseConfig(
            width=args.width or warehouse.width,
            height=args.height or warehouse.height,
            shelf_rectangles=warehouse.shelf_rectangles,
        )
    config = replace(
        config,
        warehouse=warehouse,
        robot_count=args.robots or config.robot_count,
        max_steps=args.steps or config.max_steps,
        random_seed=args.seed if args.seed is not None else config.random_seed,
        render_fps=args.fps or config.render_fps,
        dynamic_obstacles_enabled=args.dynamic_obstacles or config.dynamic_obstacles_enabled,
        initial_battery=args.battery if args.battery is not None else config.initial_battery,
    )

    if args.controller == "erl":
        model_path = args.model if args.model.exists() else args.model.with_suffix(".npz")
        if not model_path.exists():
            parser.error(
                f"No trained policy found at {args.model}. "
                "Train one first:  py -3 scripts\\train_erl.py"
            )
        simulation = PolicyDrivenCoordinator(
            config=config,
            robot_count=config.robot_count,
            max_steps=config.max_steps,
            policy=model_path,
            exploration=args.exploration,
            observation_steps=config.max_steps,
            seed=config.random_seed,
        )
        print(f"Controller: ERL policy loaded from {model_path}")
    else:
        simulation = DynamicObstacleCoordinator(
            config=config, robot_count=config.robot_count, max_steps=config.max_steps
        )
        print("Controller: A* baseline")

    print("Charging stations:", [(station.station_id, station.position) for station in simulation.stations])
    print(
        f"Warehouse: {config.warehouse.width} x {config.warehouse.height} | robots: {config.robot_count} "
        f"| battery: {config.initial_battery} | render FPS: {config.render_fps}"
    )
    Renderer(simulation, fps=config.render_fps).run()
