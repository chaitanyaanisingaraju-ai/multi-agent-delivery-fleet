"""Colours, fonts and small drawing helpers for the operations console."""

from __future__ import annotations

import colorsys

import pygame

# --------------------------------------------------------------------- colours

BACKGROUND = (13, 17, 23)
PANEL = (22, 27, 34)
PANEL_RAISED = (28, 34, 43)
PANEL_BORDER = (44, 53, 66)
PANEL_BORDER_LIGHT = (62, 74, 92)

TEXT = (231, 237, 243)
TEXT_SECONDARY = (150, 166, 184)
TEXT_MUTED = (104, 120, 138)
TEXT_INVERSE = (13, 17, 23)

ACCENT = (56, 152, 255)
ACCENT_DIM = (32, 84, 143)
GOOD = (63, 196, 131)
WARN = (245, 168, 44)
ALERT = (247, 94, 94)
CHARGING = (255, 209, 71)

FLOOR = (25, 31, 40)
FLOOR_ALT = (28, 35, 45)
GRID_LINE = (34, 42, 53)
AISLE_MARK = (41, 51, 64)

SHELF_TOP = (128, 92, 52)
SHELF_FACE = (94, 66, 36)
SHELF_EDGE = (150, 112, 66)
SHELF_LABEL = (247, 226, 194)

STATION = (255, 209, 71)
STATION_DIM = (122, 99, 32)
DISPATCH = (109, 132, 255)
DISPATCH_DIM = (52, 63, 128)
OBSTACLE = (214, 96, 52)

SEVERITY = {
    "info": TEXT_SECONDARY,
    "good": GOOD,
    "warn": WARN,
    "alert": ALERT,
    "charging": CHARGING,
}


def robot_colour(robot_id: int) -> tuple[int, int, int]:
    """A distinct, consistently bright hue per robot.

    Robots also carry a number label, so the colours only need to separate
    neighbours at a glance rather than be identifiable in isolation.  The golden
    -ratio step keeps consecutive IDs far apart on the wheel.
    """
    hue = (robot_id * 0.6180339887) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.62, 1.0)
    return (int(red * 255), int(green * 255), int(blue * 255))


def battery_colour(fraction: float) -> tuple[int, int, int]:
    if fraction <= 0.12:
        return ALERT
    if fraction <= 0.3:
        return WARN
    return GOOD


def mix(first, second, amount: float):
    """Blend two colours; ``amount`` 0 gives the first, 1 gives the second."""
    amount = max(0.0, min(1.0, amount))
    return tuple(int(a + (b - a) * amount) for a, b in zip(first, second))


def with_alpha(colour, alpha: int):
    return (colour[0], colour[1], colour[2], alpha)


# ----------------------------------------------------------------------- fonts

_FONT_CANDIDATES = (
    "Segoe UI",
    "Inter",
    "Helvetica Neue",
    "DejaVu Sans",
    "Arial",
)
_MONO_CANDIDATES = ("Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Courier New")


class Fonts:
    """Loaded once and shared; SysFont lookups are surprisingly slow."""

    def __init__(self, scale: float = 1.0) -> None:
        def build(size: int, bold: bool = False, mono: bool = False):
            names = _MONO_CANDIDATES if mono else _FONT_CANDIDATES
            points = max(10, int(size * scale))
            for name in names:
                try:
                    font = pygame.font.SysFont(name, points, bold=bold)
                    if font is not None:
                        return font
                except Exception:  # pragma: no cover - platform dependent
                    continue
            return pygame.font.Font(None, points + 4)

        self.title = build(26, bold=True)
        self.heading = build(18, bold=True)
        self.subheading = build(15, bold=True)
        self.body = build(15)
        self.small = build(13)
        self.tiny = build(11)
        self.label = build(12, bold=True)
        self.number = build(30, bold=True)
        self.mono = build(13, mono=True)
        self.mono_small = build(11, mono=True)


# ------------------------------------------------------------------- drawing

def rounded_rect(
    surface: pygame.Surface,
    rect: pygame.Rect,
    colour,
    radius: int = 8,
    border: int = 0,
    border_colour=None,
) -> None:
    pygame.draw.rect(surface, colour, rect, border_radius=radius)
    if border and border_colour:
        pygame.draw.rect(surface, border_colour, rect, width=border, border_radius=radius)


def panel(surface: pygame.Surface, rect: pygame.Rect, radius: int = 10, raised: bool = False) -> None:
    rounded_rect(
        surface,
        rect,
        PANEL_RAISED if raised else PANEL,
        radius=radius,
        border=1,
        border_colour=PANEL_BORDER,
    )


def text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    value: str,
    position: tuple[int, int],
    colour=TEXT,
    align: str = "left",
) -> pygame.Rect:
    rendered = font.render(value, True, colour)
    rect = rendered.get_rect()
    if align == "center":
        rect.midtop = position
    elif align == "right":
        rect.topright = position
    else:
        rect.topleft = position
    surface.blit(rendered, rect)
    return rect


def truncate(font: pygame.font.Font, value: str, width: int) -> str:
    """Shorten text with an ellipsis so it never overruns its panel."""
    if font.size(value)[0] <= width:
        return value
    ellipsis = "..."
    while value and font.size(value + ellipsis)[0] > width:
        value = value[:-1]
    return value + ellipsis
