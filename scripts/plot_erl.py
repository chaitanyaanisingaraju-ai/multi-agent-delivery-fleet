"""Plot ERL training curves and the controller comparison for the report.

    py -3 scripts\\plot_erl.py
    py -3 scripts\\plot_erl.py --log results\\erl_training_log.csv --compare results\\erl_ea_log.csv

Reads the CSV files written by train_erl.py and evaluate_erl.py and writes PNG
figures next to them.  The CSVs remain the authoritative table view.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Categorical slots 1-4 of a validated, colourblind-safe palette, used in fixed
# order.  Colour never encodes rank here -- each series keeps its hue no matter
# how the chart is filtered.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e5e4e0"


def _style_axes(axes, title: str, xlabel: str, ylabel: str) -> None:
    axes.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left", pad=10)
    axes.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=9)
    axes.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    axes.set_facecolor(SURFACE)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _numbers(rows: list[dict[str, str]], key: str) -> list[float]:
    """Read a numeric column, turning missing and infinite entries into gaps.

    ``champion_score`` is -inf until the first held-out validation runs, and an
    un-trained learner logs NaN loss; both should leave a gap in the line rather
    than dragging the axis to infinity.
    """
    values = []
    for row in rows:
        try:
            value = float(row[key])
        except (KeyError, ValueError):
            value = float("nan")
        values.append(value if abs(value) < 1e30 else float("nan"))
    return values


def plot_training(log_path: Path, output: Path, comparison_log: Path | None = None) -> Path:
    """Four panels: fitness, completion, energy, and the learner's loss."""
    rows = read_rows(log_path)
    if not rows:
        raise ValueError(f"{log_path} contains no rows")
    generations = [int(row["generation"]) + 1 for row in rows]

    figure, axes_grid = plt.subplots(2, 2, figsize=(11, 7.5), facecolor=SURFACE)
    figure.suptitle(
        "Evolutionary Reinforcement Learning -- warehouse robot swarm",
        color=TEXT_PRIMARY,
        fontsize=13,
        x=0.02,
        ha="left",
    )

    fitness_axes = axes_grid[0][0]
    fitness_axes.plot(generations, _numbers(rows, "best_fitness"), color=SERIES[0], linewidth=2, label="Best of population")
    fitness_axes.plot(generations, _numbers(rows, "mean_fitness"), color=SERIES[1], linewidth=2, label="Population mean")
    champion = _numbers(rows, "champion_score")
    if any(value == value for value in champion):
        fitness_axes.plot(
            generations, champion, color=SERIES[2], linewidth=2, linestyle="--", label="Champion (held-out seeds)"
        )
    if comparison_log is not None and comparison_log.exists():
        other = read_rows(comparison_log)
        fitness_axes.plot(
            [int(row["generation"]) + 1 for row in other],
            _numbers(other, "best_fitness"),
            color=SERIES[3],
            linewidth=2,
            label="Evolution only (no learner)",
        )
    _style_axes(fitness_axes, "Fitness per generation", "Generation", "Episode fitness")
    fitness_axes.legend(frameon=False, fontsize=8, labelcolor=TEXT_SECONDARY)

    completion_axes = axes_grid[0][1]
    completion_axes.plot(
        generations, [value * 100 for value in _numbers(rows, "best_completion")],
        color=SERIES[0], linewidth=2, label="Best of population",
    )
    completion_axes.plot(
        generations, [value * 100 for value in _numbers(rows, "mean_completion")],
        color=SERIES[1], linewidth=2, label="Population mean",
    )
    _style_axes(completion_axes, "Tasks completed", "Generation", "Completion rate (%)")
    completion_axes.set_ylim(0, 105)
    completion_axes.legend(frameon=False, fontsize=8, labelcolor=TEXT_SECONDARY)

    energy_axes = axes_grid[1][0]
    energy_axes.plot(generations, _numbers(rows, "mean_energy"), color=SERIES[0], linewidth=2)
    _style_axes(energy_axes, "Energy consumed per episode (population mean)", "Generation", "Battery units")

    loss_axes = axes_grid[1][1]
    losses = _numbers(rows, "learner_loss")
    if any(value == value for value in losses):
        loss_axes.plot(generations, losses, color=SERIES[0], linewidth=2)
        _style_axes(loss_axes, "Double DQN loss", "Generation", "Huber loss")
    else:
        loss_axes.plot(generations, _numbers(rows, "mean_conflicts"), color=SERIES[0], linewidth=2)
        _style_axes(loss_axes, "Movement conflicts per episode", "Generation", "Conflicts")

    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(figure)
    return output


CONTROLLER_ORDER = ("erl", "astar", "greedy", "random")
#: Below this completion rate, "energy per completed task" divides by so few
#: completions that the number stops describing efficiency and starts
#: describing failure, so that panel leaves the controller out.
ENERGY_PANEL_MINIMUM_COMPLETION = 0.25


def _ordered_controllers(rows: list[dict[str, str]]) -> list[str]:
    """Controllers in a fixed order, so a hue always means the same controller."""
    present = {row["controller"] for row in rows}
    ordered = [name for name in CONTROLLER_ORDER if name in present]
    return ordered + sorted(present - set(ordered))


def _draw_grouped_bars(axes, rows, controllers, robot_counts, key, scale, decimals) -> None:
    width = 0.8 / max(1, len(controllers))
    highest = 0.0
    for index, controller in enumerate(controllers):
        # The colour comes from the controller's fixed slot, not from its
        # position in this panel, so dropping one series never repaints another.
        colour = SERIES[CONTROLLER_ORDER.index(controller) % len(SERIES)] if controller in CONTROLLER_ORDER else SERIES[-1]
        values = []
        for robots in robot_counts:
            match = [row for row in rows if row["controller"] == controller and int(row["robots"]) == robots]
            values.append(float(match[0][key]) * scale if match else float("nan"))
        positions = [count + (index - (len(controllers) - 1) / 2) * width for count in range(len(robot_counts))]
        bars = axes.bar(
            positions, values, width=width * 0.92, color=colour,
            label=controller.upper() if controller == "erl" else controller, zorder=2,
        )
        # Direct labels: the palette's lighter slots fall below 3:1 contrast on
        # this surface, so every bar states its own value.
        for bar, value in zip(bars, values):
            if value == value:
                highest = max(highest, value)
                axes.annotate(
                    f"{value:.{decimals}f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=7, color=TEXT_SECONDARY,
                )
    axes.set_ylim(0, highest * 1.18 if highest else 1.0)
    axes.set_xticks(range(len(robot_counts)))
    axes.set_xticklabels([f"{count} robots" for count in robot_counts])


def plot_comparison(summary_path: Path, output: Path) -> Path:
    """Grouped bars comparing controllers on completion and energy efficiency."""
    rows = read_rows(summary_path)
    if not rows:
        raise ValueError(f"{summary_path} contains no rows")
    controllers = _ordered_controllers(rows)
    robot_counts = sorted({int(row["robots"]) for row in rows})

    figure, axes_grid = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE)
    figure.suptitle("Controller comparison on held-out episodes", color=TEXT_PRIMARY, fontsize=13, x=0.02, ha="left")

    _draw_grouped_bars(axes_grid[0], rows, controllers, robot_counts, "mean_completion_rate", 100.0, 0)
    _style_axes(axes_grid[0], "Tasks completed", "", "Completion rate (%)")

    # A controller that finishes almost nothing has a meaningless energy-per-task
    # ratio, and plotting it would compress every other bar into the baseline.
    efficient = [
        controller
        for controller in controllers
        if max(
            float(row["mean_completion_rate"]) for row in rows if row["controller"] == controller
        )
        >= ENERGY_PANEL_MINIMUM_COMPLETION
    ]
    excluded = [controller for controller in controllers if controller not in efficient]
    _draw_grouped_bars(
        axes_grid[1], rows, efficient, robot_counts, "mean_energy_per_completed_task", 1.0, 1
    )
    _style_axes(axes_grid[1], "Energy per completed task", "", "Battery units / task")
    if excluded:
        # A footnote rather than a longer title, which would run off the figure.
        figure.text(
            0.99, 0.015,
            f"Energy panel omits {', '.join(excluded)}: too few completed tasks for the ratio to mean anything.",
            color=TEXT_SECONDARY, fontsize=8, ha="right",
        )

    # One legend for the figure, above the panels, so it never sits on the data.
    handles, labels = axes_grid[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY,
        ncols=len(labels), loc="upper right", bbox_to_anchor=(0.99, 0.99),
    )

    figure.tight_layout(rect=(0, 0.05, 1, 0.90))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, facecolor=SURFACE)
    plt.close(figure)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=ROOT / "results" / "erl_training_log.csv")
    parser.add_argument("--compare", type=Path, default=None, help="A second training log to overlay, e.g. the EA ablation")
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "erl_evaluation_summary.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    written = []
    if args.log.exists():
        written.append(plot_training(args.log, args.output_dir / "erl_training_curves.png", args.compare))
    else:
        print(f"No training log at {args.log}; run scripts\\train_erl.py first.")
    if args.summary.exists():
        written.append(plot_comparison(args.summary, args.output_dir / "erl_controller_comparison.png"))
    else:
        print(f"No evaluation summary at {args.summary}; run scripts\\evaluate_erl.py first.")
    for path in written:
        print(f"Wrote {path}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
