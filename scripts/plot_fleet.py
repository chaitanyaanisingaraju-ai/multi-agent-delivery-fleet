"""Figures for the delivery-fleet experiments.

    py -3.12 scripts\\plot_fleet.py

Reads results\\fleet_*_log.csv and results\\fleet_evaluation.csv and writes

    results\\fleet_training_curves.png   validation fleet score per generation, every method
    results\\fleet_comparison.png        fleet score per controller in each scenario
    results\\fleet_cooperation.png       cooperative vs mixed vs competitive
    results\\fleet_scaling.png           fleet score against fleet size
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

BG, PANEL, GRID, TEXT, MUTED = "#0b0f17", "#131925", "#29344a", "#e4e9f2", "#808da2"
COLOURS = {
    "ccem_rl_cooperative": "#38bdf8", "ccem_rl_mixed": "#34d399", "ccem_rl_competitive": "#a78bfa",
    "ccem_cooperative": "#f472b6", "cem_rl_cooperative": "#2dd4bf", "cem_cooperative": "#e2e8f0",
    "dqn_cooperative": "#fb923c",
    "dispatch": "#fbbf24", "dispatch_race": "#b45309", "greedy": "#94a3b8", "greedy_race": "#64748b",
    "random": "#475569",
}
LABELS = {
    "ccem_rl_cooperative": "CCEM-RL cooperative", "ccem_rl_mixed": "CCEM-RL mixed",
    "ccem_rl_competitive": "CCEM-RL competitive", "ccem_cooperative": "CCEM (no gradients)",
    "cem_rl_cooperative": "CEM-RL (no coevolution)", "cem_cooperative": "Plain CEM",
    "dqn_cooperative": "DQN (conventional RL)",
    "dispatch": "Dispatcher, auction", "dispatch_race": "Dispatcher, race", "greedy": "Greedy, auction",
    "greedy_race": "Greedy, race", "random": "Random",
}

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "axes.grid": True, "grid.linewidth": 0.6, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "font.family": ["Segoe UI", "DejaVu Sans"],
})


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def label(name: str) -> str:
    return LABELS.get(name, name)


def colour(name: str) -> str:
    return COLOURS.get(name, "#e4e9f2")


def training_curves(evaluation: list[dict]) -> None:
    logs = {p.stem[len("fleet_"):-len("_log")]: read(p) for p in sorted(RESULTS.glob("fleet_*_log.csv"))}
    if not logs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, rows in logs.items():
        rows = [r for r in rows if r["val_score"] != ""]
        gens = [int(r["generation"]) for r in rows]
        axes[0].plot(gens, [float(r["val_score"]) for r in rows], color=colour(name), lw=2, label=label(name))
        axes[1].plot(gens, [100 * float(r["val_on_time"]) for r in rows], color=colour(name), lw=2)
    # No baseline line here: these are the 12 validation shifts, not the evaluation shifts.
    axes[0].set(title="Fleet score on the 12 validation shifts", xlabel="generation", ylabel="fleet score")
    axes[1].set(title="On-time deliveries on the 12 validation shifts", xlabel="generation", ylabel="% on time")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "fleet_training_curves.png", dpi=150)
    plt.close(fig)


def comparison(evaluation: list[dict], base_robots: str) -> None:
    scenarios = list(dict.fromkeys(r["scenario"] for r in evaluation))
    titles = {"normal": "Normal shift", "rush": "Congested aisles", "breakdowns": "Frequent breakdowns", "surge": "Order surge"}
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.4 * len(scenarios), 5.2))
    for ax, scenario in zip(np.atleast_1d(axes), scenarios):
        rows = sorted((r for r in evaluation if r["scenario"] == scenario and r["robots"] == base_robots
                       and r["controller"] != "random"), key=lambda r: float(r["fleet_score"]))
        y = np.arange(len(rows))
        ax.barh(y, [float(r["fleet_score"]) for r in rows], xerr=[float(r["fleet_score_sem"]) for r in rows],
                color=[colour(r["controller"]) for r in rows], ecolor=MUTED, height=0.72)
        ax.set_yticks(y, [label(r["controller"]) for r in rows], fontsize=8.5)
        ax.set(title=titles.get(scenario, scenario), xlabel="fleet score")
        ax.grid(axis="y", visible=False)
        ax.tick_params(labelleft=True)
    fig.tight_layout()
    fig.savefig(RESULTS / "fleet_comparison.png", dpi=150)
    plt.close(fig)


def cooperation(evaluation: list[dict], base_robots: str) -> None:
    names = ["ccem_rl_cooperative", "ccem_rl_mixed", "ccem_rl_competitive", "dispatch", "dispatch_race", "greedy", "greedy_race"]
    rows = {r["controller"]: r for r in evaluation if r["scenario"] == "normal" and r["robots"] == base_robots}
    names = [n for n in names if n in rows]
    if not names:
        return
    panels = [("fleet_score", "Fleet score", 1.0), ("on_time_rate", "On-time deliveries (%)", 100.0),
              ("wasted_trips", "Wasted trips per shift", 1.0), ("energy_per_delivery", "Energy per delivery", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    x = np.arange(len(names))
    for ax, (key, title, scale) in zip(axes, panels):
        ax.bar(x, [scale * float(rows[n][key]) for n in names], color=[colour(n) for n in names], width=0.72)
        ax.set_xticks(x, [label(n).replace(" ", "\n", 1) for n in names], fontsize=7.5)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Individual versus fleet: cooperative auction against competitive race", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(RESULTS / "fleet_cooperation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def scaling(evaluation: list[dict]) -> None:
    rows = [r for r in evaluation if r["scenario"] == "normal" and r["controller"] != "random"]
    sizes = sorted({int(r["robots"]) for r in rows})
    if len(sizes) < 2:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for name in dict.fromkeys(r["controller"] for r in rows):
        points = sorted((int(r["robots"]), float(r["fleet_score"]) / int(r["robots"])) for r in rows if r["controller"] == name)
        ax.plot(*zip(*points), marker="o", lw=2, color=colour(name), label=label(name))
    ax.set(title="Scaling: score per robot as the fleet grows", xlabel="robots in the fleet", ylabel="fleet score per robot")
    ax.set_xticks(sizes)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "fleet_scaling.png", dpi=150)
    plt.close(fig)


def main() -> int:
    path = RESULTS / "fleet_evaluation.csv"
    evaluation = read(path) if path.exists() else []
    training_curves(evaluation)
    if evaluation:
        base = max((r["robots"] for r in evaluation), key=lambda n: sum(r["robots"] == n for r in evaluation))
        comparison(evaluation, base)
        cooperation(evaluation, base)
        scaling(evaluation)
    print("Figures written to", RESULTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
