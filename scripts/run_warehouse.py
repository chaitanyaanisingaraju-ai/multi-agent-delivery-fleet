"""Launch the warehouse fleet operations console.

Examples
--------
    py -3.12 scripts\run_warehouse.py
    py -3.12 scripts\run_warehouse.py --controller dispatch --robots 12
    py -3.12 scripts\run_warehouse.py --controller ccem_rl_competitive --speed 20
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", help="model name (e.g. ccem_rl_cooperative), 'dispatch' or 'greedy'")
    parser.add_argument("--robots", type=int)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--speed", type=float, default=8.0, help="simulation ticks per second")
    parser.add_argument("--width", type=int, help="window width (default: fit the screen)")
    parser.add_argument("--height", type=int)
    parser.add_argument("--scenario", default="normal", choices=["normal", "rush", "breakdowns", "surge"])
    parser.add_argument("--tab", choices=["robot", "ops"], help="with --screenshot: which side panel to show")
    parser.add_argument("--screenshot", type=Path, help="render one frame to this PNG and exit (no window)")
    parser.add_argument("--ticks", type=int, default=260, help="with --screenshot: ticks to simulate first")
    args = parser.parse_args(argv)
    if args.screenshot:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    from delivery_fleet.config import load_fleet_config
    from delivery_fleet.console import Console

    floor, sim, _ = load_fleet_config(ROOT / "configs" / "fleet_config.yaml")
    size = (args.width or 1600, args.height or 900) if (args.width or args.height or args.screenshot) else None
    if args.robots:
        sim = replace(sim, n_robots=args.robots)
    console = Console(ROOT / "models", sim, floor, seed=args.seed, size=size, scenario=args.scenario,
                      tick_rate=args.speed, controller=args.controller)
    if args.screenshot:
        console.screenshot(args.screenshot, args.ticks, args.tab)
    else:
        console.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
