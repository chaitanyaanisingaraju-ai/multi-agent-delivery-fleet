"""Print one complete state -> action -> reward -> next-state cycle of a trained robot.

    py -3.12 scripts\\trace_decision.py                       # main team, robot 1
    py -3.12 scripts\\trace_decision.py --model cem_cooperative --robot 3 --after 150

Runs a normal shift with the chosen team, waits until the robot has to pick a task
after tick ``--after``, and prints what it saw (the feature vector of every option),
the score the policy gave each option, the option it took, the reward it collected
until its next task decision, and the state it saw then.  Also writes the same
record to results/decision_trace.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TASK_FEATURES = [
    "is an order", "is recharge", "is wait", "time to pickup", "delivery time", "priority", "deadline slack",
    "order age", "team-mates closer", "robots chasing it", "battery margin", "congestion at pickup",
    "drop to charger", "battery level", "open orders", "urgent share", "time to charger", "charger load",
    "idle robots", "floor congestion",
]


def describe(sim, option) -> str:
    if option is None:
        return "-"
    if option[0] == "task":
        p = option[1]
        return f"take P{p.id} ({['standard', 'express', 'urgent'][p.priority]} {p.kind}, {sim.place(p.pickup)} > {sim.place(p.drop)})"
    return "recharge" if option[0] == "charge" else "wait / reposition"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ccem_rl_cooperative")
    parser.add_argument("--robot", type=int, default=1, help="robot number (1-based)")
    parser.add_argument("--after", type=int, default=120, help="first decision at or after this tick")
    parser.add_argument("--seed", type=int, default=50_003)
    args = parser.parse_args(argv)

    import numpy as np
    from delivery_fleet.config import load_fleet_config
    from delivery_fleet.policy import make_controllers
    from delivery_fleet.rollout import get_floor
    from delivery_fleet.sim import FleetSim, STATE_NAMES
    from delivery_fleet.trainer import load_team

    floor_cfg, cfg, _ = load_fleet_config(ROOT / "configs" / "fleet_config.yaml")
    genomes, spec, meta = load_team(ROOT / "models" / f"fleet_{args.model}")
    sim = FleetSim(get_floor(floor_cfg), cfg, make_controllers("neural", cfg.n_robots, genomes, spec), seed=args.seed)
    rid = args.robot - 1
    robot = sim.robots[rid]

    def task_view(entry):
        r, feats, mask, options = entry
        scores = np.asarray(sim.controllers[rid].task_scores(feats, mask, sim, r), dtype=float)
        rows = []
        for k, option in enumerate(options):
            rows.append(dict(option=k, what=describe(sim, option), allowed=bool(mask[k]),
                             score=float(scores[k]) if mask[k] else None,
                             features={n: round(float(v), 3) for n, v in zip(TASK_FEATURES, feats[k])}))
        return rows

    record = {}
    while not sim.done:
        sim.advance()
        pending = sim.pending()
        if not pending:
            continue
        mine = next((p for p in pending if p[0].id == rid), None)
        if mine is not None and sim.t >= args.after and "state" not in record:
            record["tick"] = sim.t
            record["robot_state"] = dict(position=sim.place(robot.node), battery=round(robot.battery, 1),
                                         delivered=robot.delivered)
            record["state"] = task_view(mine)
            own0, team0 = robot.total, sim.team_cum
        elif mine is not None and "state" in record:
            record["next_tick"] = sim.t
            record["reward_own"] = round(robot.total - own0, 3)
            record["reward_team_share"] = round((sim.team_cum - team0) / sim.n, 3)
            record["next_robot_state"] = dict(position=sim.place(robot.node), battery=round(robot.battery, 1),
                                              delivered=robot.delivered)
            record["next_state"] = task_view(mine)
            break
        scores = [sim.controllers[p[0].id].task_scores(p[1], p[2], sim, p[0]) for p in pending]
        sim.resolve(pending, scores)
        if mine is not None and "action" not in record and "state" in record:
            record["action"] = describe(sim, ("task", robot.target_pkg) if robot.target_pkg is not None else
                                        ("charge",) if robot.state in (3, 5, 6) else ("wait",))
            record["action_state"] = STATE_NAMES[robot.state]
            record["route_decisions"] = 0

    print(f"Team: {args.model}   robot R{args.robot}   shift seed {args.seed}\n")
    print(f"STATE at tick {record['tick']}: robot at {record['robot_state']['position']}, "
          f"battery {record['robot_state']['battery']}%, {record['robot_state']['delivered']} delivered so far")
    print(f"  {'#':>2} {'option':48s} {'allowed':>7} {'score':>7}   pickup  deliv  prio  slack  mates  batt")
    for row in record["state"]:
        f = row["features"]
        score = f"{row['score']:7.2f}" if row["score"] is not None else "      -"
        print(f"  {row['option']:>2} {row['what'][:48]:48s} {str(row['allowed']):>7} {score}   "
              f"{f['time to pickup']:6.2f} {f['delivery time']:6.2f} {f['priority']:5.2f} {f['deadline slack']:6.2f} "
              f"{f['team-mates closer']:6.2f} {f['battery margin']:5.2f}")
    print(f"\nACTION: {record['action']}  (robot is now '{record['action_state']}')")
    print(f"\nREWARD until its next task decision at tick {record['next_tick']}: "
          f"own {record['reward_own']:+.2f}, share of team reward {record['reward_team_share']:+.2f}")
    print(f"\nNEXT STATE at tick {record['next_tick']}: robot at {record['next_robot_state']['position']}, "
          f"battery {record['next_robot_state']['battery']}%, {record['next_robot_state']['delivered']} delivered")
    for row in record["next_state"]:
        if row["allowed"]:
            print(f"  {row['option']:>2} {row['what'][:48]:48s} score {row['score']:6.2f}")
    out = ROOT / "results" / "decision_trace.json"
    out.write_text(json.dumps(record, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
