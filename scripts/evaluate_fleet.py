"""Compare every trained team and every baseline on the same held-out shifts.

    py -3.12 scripts\\evaluate_fleet.py
    py -3.12 scripts\\evaluate_fleet.py --episodes 40 --robots 6 8 12
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delivery_fleet.config import load_fleet_config
from delivery_fleet.evaluation import discover, evaluate, write_csv
from delivery_fleet.rollout import SCENARIOS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=30, help="held-out shifts per controller and scenario")
    parser.add_argument("--seed-start", type=int, default=50_000)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--robots", nargs="+", type=int, default=None, help="extra fleet sizes for the scaling table")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "fleet_evaluation.csv")
    args = parser.parse_args(argv)

    floor, sim, _ = load_fleet_config(ROOT / "configs" / "fleet_config.yaml")
    entries = discover(ROOT / "models")
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    rows = evaluate(entries, sim, floor, seeds, args.scenarios, [sim.n_robots], args.workers)
    sizes = [n for n in (args.robots if args.robots is not None else [6, 12]) if n != sim.n_robots]
    if sizes:
        rows += evaluate(entries, sim, floor, seeds, ["normal"], sizes, args.workers)
    write_csv(rows, args.output)

    for scenario in args.scenarios:
        print(f"\n{scenario.upper()}  ({sim.n_robots} robots, {args.episodes} held-out shifts)")
        print(f"{'controller':28s} {'score':>7s} {'+/-':>5s} {'deliv':>6s} {'on-time':>8s} {'urgent':>7s} "
              f"{'energy':>7s} {'wasted':>7s} {'fair':>5s}")
        block = [r for r in rows if r["scenario"] == scenario and r["robots"] == sim.n_robots]
        for r in sorted(block, key=lambda r: -r["fleet_score"]):
            print(f"{r['label']:28s} {r['fleet_score']:7.1f} {r['fleet_score_sem']:5.1f} {r['delivered']:6.1f} "
                  f"{r['on_time_rate']:8.0%} {r['urgent_on_time_rate']:7.0%} {r['energy_per_delivery']:7.1f} "
                  f"{r['wasted_trips']:7.1f} {r['fairness']:5.2f}")
    for n in sizes:
        print(f"\nFLEET OF {n}  (normal shift, same workload per robot)")
        block = [r for r in rows if r["scenario"] == "normal" and r["robots"] == n]
        for r in sorted(block, key=lambda r: -r["fleet_score"]):
            print(f"{r['label']:28s} {r['fleet_score']:7.1f} {r['fleet_score_sem']:5.1f} {r['delivered']:6.1f} "
                  f"{r['on_time_rate']:8.0%}")
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
