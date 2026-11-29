"""Train a delivery fleet.

Examples
--------
    py -3.12 scripts\train_fleet.py                                   # CCEM-RL, cooperative
    py -3.12 scripts\train_fleet.py --mode competitive
    py -3.12 scripts\train_fleet.py --method dqn                      # conventional RL baseline
    py -3.12 scripts\train_fleet.py --suite                           # every run the report needs
    py -3.12 scripts\train_fleet.py --generations 4 --population 6 --workers 1   # smoke run
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delivery_fleet.config import load_fleet_config
from delivery_fleet.trainer import Trainer

# (run name, method, mode) -- the comparisons the write-up is built on.
SUITE = [
    ("ccem_rl_cooperative", "ccem_rl", "cooperative"),
    ("ccem_rl_mixed", "ccem_rl", "mixed"),
    ("ccem_rl_competitive", "ccem_rl", "competitive"),
    ("ccem_cooperative", "ccem", "cooperative"),
    ("cem_rl_cooperative", "cem_rl", "cooperative"),
    ("cem_cooperative", "cem", "cooperative"),
    ("dqn_cooperative", "dqn", "cooperative"),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fleet_config.yaml")
    parser.add_argument("--method", choices=("ccem_rl", "ccem", "cem_rl", "cem", "dqn"))
    parser.add_argument("--mode", choices=("cooperative", "competitive", "mixed"))
    parser.add_argument("--suite", action="store_true", help="train every method/mode used in the comparison")
    parser.add_argument("--only", nargs="*", help="with --suite: run names to (re)train")
    parser.add_argument("--generations", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--robots", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--name", help="run name (default: <method>_<mode>)")
    parser.add_argument("--out-dir", type=Path, help="write the model and log here instead of models/ and results/")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override any training setting, e.g. --set sigma_init=0.5 epsilon_start=1.0")
    args = parser.parse_args(argv)

    floor, sim, train = load_fleet_config(args.config)
    overrides = {k: getattr(args, k) for k in ("generations", "population", "workers", "seed") if getattr(args, k) is not None}
    for item in args.set:
        key, value = item.split("=", 1)
        current = getattr(train, key)
        overrides[key] = type(current)(value) if not isinstance(current, bool) else value.lower() in ("1", "true")
    train = replace(train, **overrides)
    if args.robots:
        sim = replace(sim, n_robots=args.robots)

    if args.suite:
        runs = [r for r in SUITE if not args.only or r[0] in args.only]
    else:
        method, mode = args.method or train.method, args.mode or train.mode
        runs = [(args.name or f"{method}_{mode}", method, mode)]

    for name, method, mode in runs:
        print(f"\n=== {name}: method={method} mode={mode} robots={sim.n_robots} "
              f"generations={train.generations} population={train.population} ===", flush=True)
        try:
            trainer = Trainer(replace(train, method=method, mode=mode), sim, floor,
                              model_path=(args.out_dir or ROOT / "models") / f"fleet_{name}",
                              log_path=(args.out_dir or ROOT / "results") / f"fleet_{name}_log.csv")
        except ImportError as error:
            print(f"  skipped: {method} needs PyTorch ({error}).  Install it with 'pip install torch', "
                  f"or train a gradient-free team with --method ccem.")
            continue
        summary = trainer.train()
        print(f"best validation fleet score {summary['best_score']:.1f} at generation {summary['best_generation']} "
              f"({summary['episodes']} episodes, {summary['seconds']:.0f}s) -> models/fleet_{name}.npz", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
