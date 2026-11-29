"""Light-theme result figures for the report and the slides.

    py -3.12 scripts\\make_report_figures.py      -> report/figures/*.png  and  results/report_numbers.json

Reads the training logs in results/, results/seeds/ and results/sensitivity/, and the held-out evaluation in
results/fleet_evaluation.csv (and results/seed_evaluation.csv if it exists).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 14, "axes.titlesize": 16, "legend.fontsize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})
C = {"ccem_rl_cooperative": "#2f5fa7", "ccem_rl_mixed": "#2e8b57", "ccem_rl_competitive": "#8e44ad",
     "ccem_cooperative": "#d6487e", "cem_rl_cooperative": "#16a2a2", "cem_cooperative": "#555555",
     "dqn_cooperative": "#e67e22", "dispatch": "#c7851a", "dispatch_race": "#8a5a12", "greedy": "#9aa5b1",
     "greedy_race": "#6b7280", "random": "#c0c0c0"}
L = {"ccem_rl_cooperative": "CCEM-RL (proposed)", "ccem_rl_mixed": "CCEM-RL, mixed",
     "ccem_rl_competitive": "CCEM-RL, competitive", "ccem_cooperative": "CCEM (no gradients)",
     "cem_rl_cooperative": "CEM-RL (no coevolution)", "cem_cooperative": "Plain CEM",
     "dqn_cooperative": "Double DQN", "dispatch": "Dispatcher (auction)", "dispatch_race": "Dispatcher (race)",
     "greedy": "Greedy (auction)", "greedy_race": "Greedy (race)", "random": "Random"}
NUM: dict = {}


def read(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def log(name: str, folder: Path = RES) -> list[dict]:
    return read(folder / f"fleet_{name}_log.csv")


def val_series(rows):
    pts = [(int(r["generation"]), float(r["val_score"]), int(r["episodes"])) for r in rows if r["val_score"]]
    return np.array(pts)


def moving(x, k=10):
    x = np.asarray(x, float)
    return np.array([x[max(0, i - k + 1):i + 1].mean() for i in range(len(x))])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def dispatcher_on_validation() -> float:
    from delivery_fleet.config import load_fleet_config
    from delivery_fleet.policy import make_controllers
    from delivery_fleet.rollout import get_floor
    from delivery_fleet.sim import FleetSim
    floor_cfg, cfg, train = load_fleet_config(ROOT / "configs" / "fleet_config.yaml")
    floor = get_floor(floor_cfg)
    scores = [FleetSim(floor, cfg, make_controllers("dispatch", cfg.n_robots), seed=s).run()["fleet_score"]
              for s in train.validation_seeds]
    return float(np.mean(scores))


MAIN = ["ccem_rl_cooperative", "ccem_cooperative", "cem_rl_cooperative", "cem_cooperative", "dqn_cooperative"]


def learning_curves(disp_val):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for name in MAIN + ["ccem_rl_mixed", "ccem_rl_competitive"]:
        v = val_series(log(name))
        ax.plot(v[:, 0], v[:, 1], lw=2.4 if name == "ccem_rl_cooperative" else 1.5, color=C[name], label=L[name],
                alpha=1 if name in MAIN else 0.7)
    ax.axhline(disp_val, color=C["dispatch"], ls="--", lw=1.6, label="Dispatcher (hand-tuned)")
    ax.axvline(60, color="#999", ls=":", lw=1.2)
    ax.text(61, 47, "split into one\npopulation per robot", fontsize=10, color="#666")
    ax.set(xlabel="generation (192 shifts each; 64 for DQN)", ylabel="fleet score (12 validation shifts)",
           title="Learning curves: fleet score on validation shifts")
    ax.legend(ncol=2, fontsize=12, loc="center right", bbox_to_anchor=(1.0, 0.36))
    save(fig, "learning_curves.png")


def reward_curve():
    rows = log("ccem_rl_cooperative")
    g = np.array([int(r["generation"]) for r in rows])
    ep = np.array([int(r["episodes"]) for r in rows])
    mean = np.array([float(r["train_mean"]) for r in rows])
    best = np.array([float(r["train_best"]) for r in rows])
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(ep, mean, color="#9db4d8", lw=1, label="population mean reward per shift")
    ax.plot(ep, moving(mean, 10), color=C["ccem_rl_cooperative"], lw=2.6, label="moving average (10 generations)")
    ax.plot(ep, moving(best, 10), color="#2e8b57", lw=1.6, ls="--", label="best candidate (moving average)")
    ax.set(xlabel="training shifts (episodes)", ylabel="fleet score (episode return)",
           title="CCEM-RL: reward against training episodes")
    ax.legend(fontsize=12, loc="lower right")
    save(fig, "reward_curve.png")
    NUM["reward_first_gen_mean"] = float(mean[0])
    NUM["reward_last20_mean"] = float(mean[-20:].mean())


def seeds_plot():
    folder = RES / "seeds"
    fig, ax = plt.subplots(figsize=(11, 5))
    summary = {}
    for base in ("ccem_rl_cooperative", "cem_cooperative", "dqn_cooperative"):
        curves = [val_series(log(base))]
        for s in (8, 9):
            p = folder / f"fleet_{base}_seed{s}_log.csv"
            if p.exists():
                curves.append(val_series(read(p)))
        n = min(len(c) for c in curves)
        arr = np.stack([c[:n, 1] for c in curves])
        x = curves[0][:n, 0]
        m, sd = arr.mean(0), arr.std(0)
        ax.plot(x, m, color=C[base], lw=2.4, label=f"{L[base]} ({len(curves)} seeds)")
        ax.fill_between(x, m - sd, m + sd, color=C[base], alpha=0.18)
        summary[base] = dict(runs=len(curves), final_mean=float(arr[:, -5:].mean()),
                             final_std_between_runs=float(arr[:, -5:].mean(1).std()),
                             best_mean=float(arr.max(1).mean()))
    ax.set(xlabel="generation", ylabel="fleet score (validation)", title="Consistency across independent runs (mean +/- std)")
    ax.legend(fontsize=12, loc="lower right")
    save(fig, "seeds.png")
    NUM["seeds"] = summary


def exploration_plot():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for name in ("ccem_rl_cooperative", "cem_cooperative", "cem_rl_cooperative"):
        rows = log(name)
        ax.plot([int(r["generation"]) for r in rows], [float(r["sigma"]) for r in rows], color=C[name], lw=2, label=L[name])
    ax.set_yscale("log")
    ax.set(xlabel="generation", ylabel="mean sampling std  sigma", title="CEM exploration shrinks as elites agree")
    ax.legend(fontsize=12)
    ax = axes[1]
    g = np.arange(120)
    eps = 0.4 + np.minimum(1.0, g / (120 * 0.6)) * (0.05 - 0.4)
    ax.plot(g, eps, color=C["dqn_cooperative"], lw=2.4)
    ax.set(xlabel="generation", ylabel="epsilon", title="DQN: epsilon-greedy schedule", ylim=(0, 0.45))
    save(fig, "exploration.png")
    rows = log("cem_cooperative")
    NUM["sigma_start"], NUM["sigma_end"] = float(rows[0]["sigma"]), float(rows[-1]["sigma"])


def sensitivity_plot():
    folder = RES / "sensitivity"
    if not folder.exists():
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    base = val_series(log("cem_cooperative"))
    base = base[base[:, 0] <= 60]
    sens = {}
    panels = [("Initial spread sigma_0", [("cem_sigma0.3", "sigma_0 = 0.3", "sigma0.3"),
                                           (None, "sigma_0 = 1.0 (default)", "sigma1.0"),
                                           ("cem_sigma3.0", "sigma_0 = 3.0", "sigma3.0")]),
              ("Extra noise eta", [("cem_noise0.0", "eta = 0 (none)", "noise0.0"),
                                   (None, "eta = 0.10 -> 0.01 (default)", "noise0.1"),
                                   ("cem_noise0.3", "eta = 0.3 (constant)", "noise0.3")]),
              ("DQN epsilon start", [("dqn_eps0.1", "epsilon 0.1 -> 0.05", "eps0.1"),
                                     ("__dqn", "epsilon 0.4 -> 0.05 (default)", "eps0.4"),
                                     ("dqn_eps1.0", "epsilon 1.0 -> 0.05", "eps1.0")])]
    colours = ["#2f5fa7", "#333333", "#d6487e"]
    for ax, (title, runs) in zip(axes, panels):
        for (name, label, key), col in zip(runs, colours):
            if name is None:
                v = base
            elif name == "__dqn":
                v = val_series(log("dqn_cooperative"))
                v = v[v[:, 0] <= 60]
            else:
                p = folder / f"fleet_{name}_log.csv"
                if not p.exists():
                    continue
                v = val_series(read(p))
            ax.plot(v[:, 0], v[:, 1], lw=2.2, color=col, label=label)
            sens[key] = dict(final=float(v[-3:, 1].mean()), best=float(v[:, 1].max()))
        ax.set(title=title, xlabel="generation", ylabel="fleet score (validation)")
        ax.legend(fontsize=11, loc="lower right")
    save(fig, "sensitivity.png")
    NUM["sensitivity"] = sens


def regret_plot():
    # R*: best validation score any method reached; regret = shortfall of the reward actually collected
    best = max(val_series(log(n))[:, 1].max() for n in MAIN)
    NUM["regret_reference"] = float(best)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    out = {}
    for name in MAIN:
        rows = log(name)
        ep = np.array([int(r["episodes"]) for r in rows])
        per_gen = np.diff(np.concatenate([[0], ep]))
        mean = np.array([float(r["train_mean"]) for r in rows])
        cum = np.cumsum(per_gen * (best - mean))
        ax.plot(ep, cum / 1000, color=C[name], lw=2.2, label=L[name])
        v = val_series(rows)
        reach = next((int(e) for g, s, e in v if s >= NUM["dispatch_val"]), None)
        out[name] = dict(cumulative_regret=float(cum[-1]), regret_per_shift_last20=float((best - mean[-20:]).mean()),
                         shifts_to_dispatcher_level=reach, seconds=float(rows[-1]["seconds"]),
                         shifts=int(ep[-1]))
    ax.set(xlabel="training shifts (episodes)", ylabel="cumulative regret (thousands)",
           title=f"Cumulative regret against the best validation score ({best:.1f})")
    ax.legend(fontsize=12)
    save(fig, "regret.png")
    NUM["regret"] = out


def comparison_plot(ev):
    rows = [r for r in ev if r["scenario"] == "normal" and r["robots"] == "8"]
    rows.sort(key=lambda r: float(r["fleet_score"]))
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(rows))
    ax.barh(y, [float(r["fleet_score"]) for r in rows], xerr=[float(r["fleet_score_sem"]) for r in rows],
            color=[C.get(r["controller"], "#999") for r in rows], height=0.7, ecolor="#444")
    for i, r in enumerate(rows):
        ax.text(max(float(r["fleet_score"]), 0) + 2.5, i, f"{float(r['fleet_score']):.1f}", va="center", fontsize=10.5)
    ax.set_yticks(y, [L.get(r["controller"], r["controller"]) for r in rows])
    ax.set(xlabel="fleet score (mean of 40 held-out shifts, +/- SEM)", title="Normal shift, 8 robots")
    ax.grid(axis="y", visible=False)
    save(fig, "comparison.png")


def scenario_plot(ev):
    names = ["ccem_rl_cooperative", "dispatch", "dispatch_race", "greedy", "dqn_cooperative"]
    cases = [("normal", "8", "Normal"), ("rush", "8", "Congested"), ("breakdowns", "8", "Breakdowns"),
             ("surge", "8", "Surge"), ("normal", "6", "6 robots"), ("normal", "12", "12 robots")]
    get = {(r["scenario"], r["robots"], r["controller"]): float(r["fleet_score"]) for r in ev}
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.16
    x = np.arange(len(cases))
    for k, n in enumerate(names):
        vals = [get.get((s, rb, n), np.nan) for s, rb, _ in cases]
        ax.bar(x + (k - 2) * w, vals, w, color=C[n], label=L[n])
    ax.set_xticks(x, [c[2] for c in cases])
    ax.set(ylabel="fleet score", title="Fleet score under stress and at other fleet sizes")
    ax.legend(ncol=3, fontsize=12)
    ax.grid(axis="x", visible=False)
    save(fig, "scenarios.png")


def cooperation_plot(ev):
    get = {(r["scenario"], r["robots"], r["controller"]): r for r in ev}
    pairs = [("Dispatcher", "dispatch", "dispatch_race"), ("Greedy", "greedy", "greedy_race"),
             ("Learned", "ccem_rl_cooperative", "ccem_rl_competitive")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(pairs))
    for ax, key, title in ((axes[0], "fleet_score", "Fleet score"), (axes[1], "wasted_trips", "Wasted trips per shift")):
        coop = [float(get[("normal", "8", a)][key]) for _, a, _ in pairs]
        comp = [float(get[("normal", "8", b)][key]) for _, _, b in pairs]
        ax.bar(x - 0.2, coop, 0.38, color="#2e8b57", label="cooperative auction")
        ax.bar(x + 0.2, comp, 0.38, color="#c0392b", label="competitive race")
        for i in range(len(pairs)):
            ax.text(x[i] - 0.2, coop[i] + 0.8, f"{coop[i]:.0f}", ha="center", fontsize=12)
            ax.text(x[i] + 0.2, comp[i] + 0.8, f"{comp[i]:.0f}", ha="center", fontsize=12)
        ax.set_xticks(x, [p[0] for p in pairs])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=12, loc="lower right")
    fig.suptitle("Individual versus fleet efficiency (normal shift)", fontweight="bold")
    save(fig, "cooperation.png")


def success_plot():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for name in ("ccem_rl_cooperative", "cem_cooperative", "dqn_cooperative"):
        rows = [r for r in log(name) if r["val_score"]]
        ax.plot([int(r["generation"]) for r in rows], [100 * float(r["val_on_time"]) for r in rows], color=C[name],
                lw=2.2, label=L[name])
    ax.axhline(66, color=C["dispatch"], ls="--", lw=1.4, label="Dispatcher, held-out (66%)")
    ax.set(xlabel="generation", ylabel="% of deliveries on time", title="Success rate: on-time deliveries during training")
    ax.legend(fontsize=12)
    save(fig, "success_rate.png")


def main():
    NUM["dispatch_val"] = dispatcher_on_validation()
    learning_curves(NUM["dispatch_val"])
    reward_curve()
    seeds_plot()
    exploration_plot()
    sensitivity_plot()
    regret_plot()
    success_plot()
    ev = read(RES / "fleet_evaluation.csv")
    comparison_plot(ev)
    scenario_plot(ev)
    cooperation_plot(ev)
    (RES / "report_numbers.json").write_text(json.dumps(NUM, indent=2))
    print(json.dumps(NUM, indent=2))


if __name__ == "__main__":
    main()
