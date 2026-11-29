"""Held-out evaluation of the independent-seed runs (results/seeds) next to the main runs.

    py -3.12 scripts\\evaluate_seeds.py      -> results/seed_evaluation.csv
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from delivery_fleet.config import load_fleet_config
    from delivery_fleet.evaluation import evaluate, write_csv
    from delivery_fleet.trainer import load_team

    floor, sim, _ = load_fleet_config(ROOT / "configs" / "fleet_config.yaml")
    entries = []
    for base in ("ccem_rl_cooperative", "cem_cooperative", "dqn_cooperative"):
        paths = [(7, ROOT / "models" / f"fleet_{base}")]
        paths += [(s, ROOT / "results" / "seeds" / f"fleet_{base}_seed{s}") for s in (8, 9)]
        for seed, path in paths:
            if not path.with_suffix(".npz").exists():
                print("missing", path)
                continue
            genomes, spec, meta = load_team(path)
            entries.append(dict(name=f"{base}_seed{seed}", label=f"{base} seed {seed}", kind="neural",
                                genomes=genomes, spec=spec, protocol=meta.get("protocol", "auction")))
    seeds = list(range(50_000, 50_040))
    rows = evaluate(entries, sim, floor, seeds, ["normal"], [sim.n_robots])
    write_csv(rows, ROOT / "results" / "seed_evaluation.csv")
    for r in rows:
        print(f"{r['controller']:32s} {r['fleet_score']:6.1f} +/- {r['fleet_score_sem']:.1f}  on-time {r['on_time_rate']:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
