"""Train an Evolutionary Reinforcement Learning policy for the warehouse swarm.

Examples
--------
Smoke run (about a minute)::

    py -3 scripts\\train_erl.py --generations 5 --population 6 --steps 150 --workers 1

Default run (roughly one to two hours on a laptop)::

    py -3 scripts\\train_erl.py

Ablation against pure neuroevolution, same budget::

    py -3 scripts\\train_erl.py --mode ea --model-path models\\warehouse_ea --log-name ea_training_log.csv
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.erl.config import load_training_config
from warehouse_swarm.erl.trainer import ERLTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="ERL YAML config (default: configs/erl_config.yaml)")
    parser.add_argument("--warehouse-config", type=Path, default=None, help="Warehouse map YAML")
    parser.add_argument("--mode", choices=("erl", "ea"), default=None, help="Hybrid ERL or evolution only")
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--population", type=int, default=None, help="Population size")
    parser.add_argument("--robots", type=int, default=None, help="Robots per episode (10-20 supported)")
    parser.add_argument("--steps", type=int, default=None, help="Maximum steps per training episode")
    parser.add_argument("--battery", type=float, default=None, help="Initial battery level for every robot")
    parser.add_argument("--dynamic-obstacles", action="store_true", help="Train with moving obstacles enabled")
    parser.add_argument("--workers", type=int, default=None, help="Parallel rollout processes; 0 = auto, 1 = serial")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--model-path", type=Path, default=None, help="Where to save the champion policy")
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to write the training log")
    parser.add_argument("--log-name", default=None, help="Training log file name")
    parser.add_argument("--quiet", action="store_true", help="Suppress the per-generation progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_training_config(args.config, args.warehouse_config)

    if args.mode is not None:
        config.mode = args.mode
    if args.generations is not None:
        config.generations = args.generations
    if args.seed is not None:
        config.seed = args.seed
    if args.workers is not None:
        config.workers = args.workers
    if args.population is not None:
        config.evolution = replace(config.evolution, population_size=args.population)
        config.evolution.__post_init__()
    if args.model_path is not None:
        config.model_path = args.model_path
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.log_name is not None:
        config.log_name = args.log_name
    if args.robots is not None:
        config.env.robot_count = args.robots
    if args.steps is not None:
        config.env.max_episode_steps = args.steps
    if args.battery is not None:
        config.env.initial_battery = args.battery
    if args.dynamic_obstacles:
        config.env.dynamic_obstacles = True
    config.__post_init__()
    config.env.__post_init__()

    print("Evolutionary Reinforcement Learning -- warehouse robot swarm")
    print(f"  mode            : {config.mode}  ({'evolution + Double DQN' if config.mode == 'erl' else 'evolution only'})")
    print(f"  robots/episode  : {config.env.robot_count}")
    print(f"  episode steps   : {config.env.max_episode_steps}")
    print(f"  initial battery : {config.env.initial_battery}")
    print(f"  population      : {config.evolution.population_size} (elites {config.evolution.elite_count})")
    print(f"  generations     : {config.generations}")
    print(f"  parallel workers: {config.resolved_workers()}")
    print(f"  dynamic obstacles: {config.env.dynamic_obstacles}")
    print()

    trainer = ERLTrainer(config)
    summary = trainer.train(progress=not args.quiet)
    print(f"\nSaved champion policy to {summary['model_path']}")
    print(f"Saved training log to    {summary['log_path']}")
    print("\nNext steps:")
    print(f"  py -3 scripts\\evaluate_erl.py --model-path {summary['model_path']}")
    print(f"  py -3 scripts\\run_simulation.py --controller erl --model {summary['model_path']}")
    return 0


if __name__ == "__main__":
    # The multiprocessing pool uses the "spawn" start method, which re-imports
    # this module in every worker; the guard is what stops that from recursing.
    raise SystemExit(main())
