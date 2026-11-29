"""Like-for-like comparison: every controller on the same held-out shifts."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from .floor import FloorConfig
from .rollout import Runner, scenario_configs
from .sim import SimConfig
from .trainer import load_team

METRICS = ["fleet_score", "delivered", "delivery_rate", "on_time_rate", "urgent_on_time_rate", "mean_delivery_time",
           "energy_per_delivery", "congestion_delay", "yields", "wasted_trips", "auction_conflicts", "failures",
           "stranded", "redistributed", "redistributed_delivered", "fairness"]
NICE = {"ccem_rl": "CCEM-RL", "ccem": "CCEM", "cem_rl": "CEM-RL", "cem": "CEM", "dqn": "DQN"}


def discover(model_dir: Path) -> list[dict]:
    """Learned teams in ``model_dir`` plus the classical baselines."""
    entries = []
    for path in sorted(Path(model_dir).glob("fleet_*.npz")):
        genomes, spec, meta = load_team(path)
        method, mode = meta.get("method", "?"), meta.get("mode", "cooperative")
        entries.append(dict(name=path.stem.replace("fleet_", ""), label=f"{NICE.get(method, method)} ({mode})",
                            kind="neural", genomes=genomes, spec=spec, protocol=meta.get("protocol", "auction")))
    entries += [
        dict(name="dispatch", label="Dispatcher (auction)", kind="dispatch", protocol="auction"),
        dict(name="dispatch_race", label="Dispatcher (race)", kind="dispatch", protocol="race"),
        dict(name="greedy", label="Greedy (auction)", kind="greedy", protocol="auction"),
        dict(name="greedy_race", label="Greedy (race)", kind="greedy", protocol="race"),
        dict(name="random", label="Random", kind="random", protocol="auction"),
    ]
    return entries


def evaluate(entries: list[dict], sim: SimConfig, floor: FloorConfig, seeds: list[int], scenarios: list[str],
             robot_counts: list[int], workers: int = 0) -> list[dict]:
    jobs, index = [], []
    for scenario in scenarios:
        for n in robot_counts:
            for entry in entries:
                base, traffic = scenario_configs(replace(sim, n_robots=n, protocol=entry["protocol"]), scenario)
                if n != sim.n_robots:          # keep the workload per robot constant
                    base = replace(base, arrival_rate=base.arrival_rate * n / sim.n_robots)
                for seed in seeds:
                    jobs.append(dict(floor=floor, sim=base, traffic=traffic, seed=seed, kind=entry["kind"],
                                     genomes=entry.get("genomes"), spec=entry.get("spec")))
                    index.append((scenario, n, entry))
    with Runner(workers) as runner:
        results = runner.map(jobs)
    grouped: dict[tuple, list[dict]] = {}
    for (scenario, n, entry), res in zip(index, results):
        grouped.setdefault((scenario, n, entry["name"], entry["label"], entry["protocol"]), []).append(res)
    rows = []
    for (scenario, n, name, label, protocol), group in grouped.items():
        row = dict(scenario=scenario, robots=n, controller=name, label=label, protocol=protocol, episodes=len(group))
        for metric in METRICS:
            row[metric] = float(np.mean([g[metric] for g in group]))
        row["fleet_score_sem"] = float(np.std([g["fleet_score"] for g in group], ddof=1) / np.sqrt(len(group)))
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
