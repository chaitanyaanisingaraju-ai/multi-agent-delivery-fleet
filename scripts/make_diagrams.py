"""Diagrams for the report and the slides (architecture, agent-environment loop, S/A/R poster).

    py -3.12 scripts\\make_diagrams.py        -> report/figures/*.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MAROON, BLUE, GREEN, AMBER, GREY, INK = "#9b1d48", "#2f5fa7", "#2e8b57", "#c7851a", "#6b7280", "#1f2933"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12})


def box(ax, x, y, w, h, title, body="", colour=BLUE, title_size=16, body_size=13.5, fill=None, left=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=2, edgecolor=colour, facecolor=fill or colour + "14"))
    if body:
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=colour)
        if left:
            ax.text(x + 0.35, y + h - 0.75, body, ha="left", va="top", fontsize=body_size, color=INK, linespacing=1.4)
        else:
            ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=body_size, color=INK, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=colour)


def arrow(ax, a, b, text="", colour=INK, rad=0.0, offset=(0, 0.18), size=13, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=18, linewidth=1.8, color=colour,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, ha="center", va="bottom",
                fontsize=size, color=colour, style="italic")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- architecture
def architecture():
    fig, ax = canvas(16, 8.0)
    ax.text(8, 7.75, "System architecture", ha="center", fontsize=18, fontweight="bold", color=INK)
    w, h, y = 3.3, 2.2, 3.7
    xs = [0.3, 4.4, 8.5, 12.6]
    box(ax, xs[0], y, w, h, "Environment", "warehouse floor\norders, deadlines\ncongestion, batteries\nbreakdowns", colour=MAROON)
    box(ax, xs[1], y, w, h, "State builder", "20 features per order\n13 features per aisle\n+ action mask", colour=BLUE)
    box(ax, xs[2], y, w, h, "RL agent (policy)", "one per robot\ntask head 20-32-1\nroute head 13-24-1\nscores every option", colour=BLUE)
    box(ax, xs[3], y, w, h, "Negotiation", "auction: highest bid\nwins, order claimed\nrace: no claims", colour=AMBER)
    arrow(ax, (xs[0] + w, y + h / 2), (xs[1], y + h / 2), "obs.")
    arrow(ax, (xs[1] + w, y + h / 2), (xs[2], y + h / 2), "state s")
    arrow(ax, (xs[2] + w, y + h / 2), (xs[3], y + h / 2), "scores")
    arrow(ax, (xs[3] + w / 2, y + h), (xs[0] + w / 2, y + h), "action a: take order k / recharge / wait / next aisle",
          rad=0.13, offset=(0, 0.32))
    box(ax, 0.3, 0.3, w, 2.4, "Reward r", "+ delivery value\n- energy used\n- flat battery\n- orders left over", colour=GREEN)
    arrow(ax, (xs[0] + w / 2, y), (xs[0] + w / 2, 2.7), "")
    box(ax, 4.4, 0.3, 11.5, 2.4, "Learner (training only): CCEM-RL",
        "CEM samples candidate policies  ->  run shifts  ->  keep the best half  ->  refit the distribution\n"
        "cooperative coevolution: one population per robot, each judged by the fleet score\n"
        "CEM-RL: a Double-DQN critic learns Q(s, a) from the transitions and nudges part of the population",
        colour=MAROON, body_size=14)
    arrow(ax, (3.6, 1.5), (4.4, 1.5), "")
    ax.text(4.0, 1.75, "return", ha="center", fontsize=13, color=GREEN, style="italic")
    arrow(ax, (xs[2] + w / 2, 2.7), (xs[2] + w / 2, y), "new weights", offset=(0.85, -0.3), colour=MAROON)
    save(fig, "architecture.png")


# ------------------------------------------------------- agent-environment loop
def loop():
    fig, ax = canvas(13, 5.6)
    ax.text(6.5, 5.25, "Agent-environment interaction loop", ha="center", fontsize=17, fontweight="bold", color=INK)
    box(ax, 0.2, 1.5, 3.3, 2.9, "Agent", "robot i's policy\npi(a | s; theta_i)\nscores every option", colour=BLUE)
    box(ax, 9.5, 1.5, 3.3, 2.9, "Environment", "warehouse floor,\norders, other robots,\ncongestion, batteries", colour=MAROON)
    arrow(ax, (3.5, 3.9), (9.5, 3.9), "action a_t: order / recharge / wait / aisle")
    arrow(ax, (9.5, 2.95), (3.5, 2.95), "next state s_t+1")
    arrow(ax, (9.5, 2.0), (3.5, 2.0), "reward r_t", colour=GREEN)
    ax.text(6.5, 0.55, "A robot decides only when it is free (task decision) or at an aisle junction (route decision).\n"
            "The time between decisions varies, so the problem is a semi-MDP.", ha="center", fontsize=13, color=GREY)
    save(fig, "agent_env_loop.png")


# ------------------------------------------------------ state / action / reward
def sar_poster():
    fig, ax = canvas(16, 7.6)
    ax.text(8, 7.35, "State, action and reward at a glance", ha="center", fontsize=19, fontweight="bold", color=INK)
    box(ax, 0.3, 0.2, 5.0, 6.8, "STATE  s",
        "For each candidate order (up to 6):\n"
        "time to pickup, delivery time\npriority (standard/express/urgent)\nslack before the deadline\n"
        "how long it has waited\nteam-mates closer to it\nrobots already chasing it\nbattery left after the job\n"
        "congestion at the pickup\n\nShared by all options:\nbattery level, open orders,\nshare of urgent orders,\n"
        "charger distance and queue,\nidle robots, floor congestion\n\n20 numbers per option,\nall scaled to about [-1, 2]",
        colour=BLUE, body_size=13.5, title_size=19, left=True)
    box(ax, 5.6, 0.2, 4.8, 6.8, "ACTION  a",
        "Task decision (when free)\n8 discrete options:\n  take order 1 ... 6\n  go and recharge\n  wait / reposition\n"
        "Infeasible ones are masked\n(e.g. not enough battery)\n\nRoute decision (at a junction)\nup to 4 options:\n"
        "  which aisle segment next\n\nPolicy: score every option,\npick the highest\n(auction resolves clashes)",
        colour=AMBER, body_size=13.5, title_size=19, left=True)
    box(ax, 10.7, 0.2, 5.0, 6.8, "REWARD  r",
        "+1 / +2 / +4 for delivering a\nstandard / express / urgent order\n\nlate: value x max(0.25, 1 - late/60)\n\n"
        "- 0.01 per unit of battery used\n- 4 if the robot runs flat\n- half the order's value for\n  every order left at the end\n\n"
        "Learning signal of robot i:\n(1-w) x own + w x team / N\nw = 1 cooperative, 0 competitive\n\nObjective: maximise the\nfleet score of the shift",
        colour=GREEN, body_size=13.5, title_size=19, left=True)
    save(fig, "sar_poster.png")


# ------------------------------------------------------------- training loop
def training_loop():
    fig, ax = canvas(16, 5.6)
    ax.text(8, 5.25, "One generation of CCEM-RL", ha="center", fontsize=17, fontweight="bold", color=INK)
    steps = [("1. Sample", "draw candidate\npolicies from\nN(mu, sigma^2)", BLUE),
             ("2. Improve", "part of them takes\ngradient steps on\nthe critic (CEM-RL)", GREY),
             ("3. Evaluate", "run shifts; each\ncandidate is scored\nby the fleet score", MAROON),
             ("4. Select", "keep the best half\n(elites)", GREEN),
             ("5. Update", "refit mu, sigma to\nthe elites; add a\nlittle noise", BLUE),
             ("6. Critic", "Double-DQN update\non recorded\ntransitions", GREY)]
    w, gap = 2.3, 0.35
    for i, (title, body, colour) in enumerate(steps):
        x = 0.3 + i * (w + gap)
        box(ax, x, 2.0, w, 2.6, title, body, colour=colour, body_size=13)
        if i < len(steps) - 1:
            arrow(ax, (x + w, 3.3), (x + w + gap, 3.3))
    arrow(ax, (0.3 + 5 * (w + gap) + w / 2, 2.0), (0.3 + w / 2, 2.0), "next generation", rad=-0.13, offset=(0, -1.45))
    ax.text(8, -0.05, "First half of training: one shared policy for all robots.  Second half: one species per robot "
            "(cooperative coevolution), no gradient steps.", ha="center", fontsize=13, color=GREY)
    save(fig, "training_loop.png")


if __name__ == "__main__":
    architecture()
    loop()
    sar_poster()
    training_loop()
    print("diagrams written to", OUT)
