"""Compare the trained ERL policy against A*, a greedy planner, and random.

Every controller is run on the same held-out episode seeds, so the table is a
like-for-like comparison.  Results are printed and written to CSV.

Examples
--------
    py -3 scripts\\evaluate_erl.py --model-path models\\warehouse_erl.npz
    py -3 scripts\\evaluate_erl.py --model-path models\\warehouse_erl.npz --robots 10 15 20 --episodes 10
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.erl.config import load_training_config
from warehouse_swarm.erl.evaluation import (
    compare_controllers,
    format_table,
    save_records,
    save_summaries,
)
from warehouse_swarm.erl.policy import QNetwork


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "warehouse_erl.npz")
    parser.add_argument("--config", type=Path, default=None, help="ERL YAML config used for the scenario")
    parser.add_argument("--warehouse-config", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=5, help="Held-out episodes per controller")
    parser.add_argument("--seed-start", type=int, default=500, help="First evaluation seed")
    parser.add_argument("--robots", type=int, nargs="+", default=None, help="Robot counts to sweep, e.g. 10 15 20")
    parser.add_argument("--steps", type=int, default=None, help="Maximum steps per evaluation episode")
    parser.add_argument("--battery", type=float, default=None, help="Initial battery level")
    parser.add_argument("--dynamic-obstacles", action="store_true")
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=["erl", "astar", "greedy", "random"],
        choices=["erl", "astar", "greedy", "random"],
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--prefix", default="erl_evaluation")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_training_config(args.config, args.warehouse_config)
    env_config = config.env
    if args.steps is not None:
        env_config.max_episode_steps = args.steps
    if args.battery is not None:
        env_config.initial_battery = args.battery
    if args.dynamic_obstacles:
        env_config.dynamic_obstacles = True
    env_config.__post_init__()

    policy = None
    controllers = list(args.controllers)
    if "erl" in controllers:
        if not Path(args.model_path).exists() and not Path(args.model_path).with_suffix(".npz").exists():
            print(f"No trained policy at {args.model_path}; skipping the erl controller.")
            print("Train one first with:  py -3 scripts\\train_erl.py")
            controllers = [name for name in controllers if name != "erl"]
        else:
            policy = QNetwork.load(args.model_path)

    seeds = [args.seed_start + index for index in range(args.episodes)]
    robot_counts = args.robots or [env_config.robot_count]

    print(f"Evaluating {', '.join(controllers)} on seeds {seeds[0]}-{seeds[-1]}")
    print(f"  robots        : {robot_counts}")
    print(f"  episode steps : {env_config.max_episode_steps}")
    print(f"  battery       : {env_config.initial_battery}")
    print(f"  dynamic obst. : {env_config.dynamic_obstacles}\n")

    summaries, records = compare_controllers(
        env_config, seeds, policy, controllers=controllers, robot_counts=robot_counts
    )
    print(format_table(summaries))

    output_dir = Path(args.output_dir)
    summary_path = save_summaries(summaries, output_dir / f"{args.prefix}_summary.csv")
    record_path = save_records(records, output_dir / f"{args.prefix}_episodes.csv")
    json_path = output_dir / f"{args.prefix}.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "scenario": env_config.to_dict(),
                "seeds": seeds,
                "robot_counts": robot_counts,
                "summaries": [asdict(summary) for summary in summaries],
            },
            handle,
            indent=2,
        )
    print(f"\nWrote {summary_path}")
    print(f"Wrote {record_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
