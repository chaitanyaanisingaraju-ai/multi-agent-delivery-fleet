"""Render a 30-second demo video of the live console (no window needed).

    py -3.12 scripts\\make_demo_video.py [out.mp4]

Storyboard (30 fps, 1600x900):
   0- 8 s  trained CCEM-RL fleet, cooperative auction
   8-12 s  a robot breaks down; its order goes back to the pool
  12-15 s  urgent order dropped on the floor
  15-25 s  protocol switched to the competitive race: wasted trips climb
  25-30 s  end-of-shift summary
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

from delivery_fleet import theme  # noqa: E402
from delivery_fleet.config import load_fleet_config  # noqa: E402
from delivery_fleet.console import Console  # noqa: E402
from delivery_fleet.sim import FAILED  # noqa: E402

FPS, SECONDS, TICKS_PER_SECOND = 30, 30, 10


def caption(console: Console, title: str, sub: str = "") -> None:
    rect = pygame.Rect(console.map_rect.left + 60, console.map_rect.top + 34, console.map_rect.width - 120, 64 if sub else 42)
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, (11, 15, 23, 225), layer.get_rect(), border_radius=10)
    pygame.draw.rect(layer, (*theme.ACCENT, 255), layer.get_rect(), width=2, border_radius=10)
    console.screen.blit(layer, rect.topleft)
    theme.text(console.screen, console.fonts.heading, title, (rect.centerx, rect.top + 9), theme.TEXT, align="center")
    if sub:
        theme.text(console.screen, console.fonts.small, sub, (rect.centerx, rect.top + 38), theme.TEXT_SECONDARY,
                   align="center")


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "submission" / "demo.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    floor, sim_cfg, _ = load_fleet_config(ROOT / "configs" / "fleet_config.yaml")
    console = Console(ROOT / "models", sim_cfg, floor, seed=21, size=(1600, 900),
                      tick_rate=TICKS_PER_SECOND, controller="ccem_rl_cooperative")
    for _ in range(140):                 # start mid-shift so the floor is busy
        console.tick()
    console._select(0)

    writer = imageio.get_writer(str(out), fps=FPS, codec="libx264", quality=8, macro_block_size=8,
                                ffmpeg_params=["-pix_fmt", "yuv420p"])
    total = FPS * SECONDS
    broken = None
    for frame in range(total):
        t = frame / FPS
        if frame == int(8 * FPS):        # breakdown
            sim = console.sim
            broken = next((r for r in sim.robots if r.carrying is not None and r.state != FAILED), sim.robots[1])
            console._select(broken.id)
            console._fail_selected()
        if frame == int(12 * FPS):       # urgent order
            console._order_at(console.floor.shelves[30])
        if frame == int(15 * FPS):       # switch to competition
            console._on_protocol("race")
            console._select(2)
        if frame == int(25 * FPS):       # jump to the end of the shift
            while not console.sim.done:
                console.tick()
        console._advance(1.0 / FPS)
        console._draw()
        if t < 8:
            caption(console, "Trained CCEM-RL fleet - cooperative auction",
                    "8 robots each choose their own orders; the highest bid wins and the order is claimed")
        elif t < 12:
            caption(console, f"Robot {broken.id + 1} breaks down",
                    "its order goes back into the pool and another robot takes it over")
        elif t < 15:
            caption(console, "Urgent order added", "the policy scores it highly and a nearby robot is sent for it")
        elif t < 25:
            caption(console, "Switched to the competitive race (no claims)",
                    "robots chase the same orders - watch WASTED TRIPS climb in the top bar")
        else:
            caption(console, "End of shift", "fleet score, deliveries and on-time rate for the whole shift")
        frame_rgb = np.transpose(pygame.surfarray.array3d(console.screen), (1, 0, 2))
        writer.append_data(frame_rgb)
    writer.close()
    pygame.quit()
    print(f"wrote {out} ({SECONDS} s, {total} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
