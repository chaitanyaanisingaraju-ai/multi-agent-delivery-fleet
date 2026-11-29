"""A very small widget set for the console.

Pygame draws pixels and nothing else, so buttons and dropdowns have to be built
by hand.  These are deliberately minimal -- enough for a control panel, no more.

Every widget follows the same two-phase contract: ``handle_event`` first for the
whole screen, then ``draw``.  Dropdowns additionally draw their open list in a
separate ``draw_overlay`` pass so the list appears above panels that were drawn
after them, which is the one piece of ordering that a flat immediate-mode
renderer cannot work out on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import pygame

from . import theme


@dataclass
class Option:
    """One entry in a dropdown."""

    value: str
    label: str
    hint: str = ""
    colour: tuple[int, int, int] | None = None


class Button:
    """A rectangular click target with hover and disabled states."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        on_click: Callable[[], None],
        *,
        accent=theme.ACCENT,
        text_colour=theme.TEXT,
        enabled: bool = True,
        font_key: str = "body",
    ) -> None:
        self.rect = rect
        self.label = label
        self.on_click = on_click
        self.accent = accent
        self.text_colour = text_colour
        self.enabled = enabled
        self.font_key = font_key
        self.hovered = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.on_click()
                return True
        return False

    def draw(self, surface: pygame.Surface, fonts: theme.Fonts) -> None:
        font = getattr(fonts, self.font_key)
        if not self.enabled:
            background = theme.PANEL
            border = theme.PANEL_BORDER
            colour = theme.TEXT_MUTED
        elif self.hovered:
            background = theme.mix(self.accent, (255, 255, 255), 0.18)
            border = background
            colour = theme.TEXT_INVERSE
        else:
            background = theme.mix(self.accent, theme.PANEL, 0.62)
            border = theme.mix(self.accent, theme.PANEL, 0.25)
            colour = self.text_colour
        theme.rounded_rect(surface, self.rect, background, radius=7, border=1, border_colour=border)
        label = font.render(self.label, True, colour)
        surface.blit(label, label.get_rect(center=self.rect.center))


class Dropdown:
    """A closed control that opens a scrollable list of options."""

    ROW_HEIGHT = 30
    MAX_VISIBLE = 9

    def __init__(
        self,
        rect: pygame.Rect,
        options: Sequence[Option],
        on_change: Callable[[str], None],
        *,
        selected: str | None = None,
        placeholder: str = "Select...",
    ) -> None:
        self.rect = rect
        self.options = list(options)
        self.on_change = on_change
        self.selected = selected if selected is not None else (self.options[0].value if self.options else None)
        self.placeholder = placeholder
        self.open = False
        self.hovered = False
        self.hover_index = -1
        self.scroll = 0

    # ------------------------------------------------------------- behaviour

    def set_options(self, options: Sequence[Option], keep_selection: bool = True) -> None:
        self.options = list(options)
        values = {option.value for option in self.options}
        if not keep_selection or self.selected not in values:
            self.selected = self.options[0].value if self.options else None
        self.scroll = 0

    def selected_option(self) -> Option | None:
        for option in self.options:
            if option.value == self.selected:
                return option
        return None

    @property
    def visible_rows(self) -> int:
        return min(self.MAX_VISIBLE, len(self.options))

    def list_rect(self, screen_height: int) -> pygame.Rect:
        height = self.visible_rows * self.ROW_HEIGHT + 8
        top = self.rect.bottom + 4
        if top + height > screen_height - 8:  # flip upwards near the bottom edge
            top = max(8, self.rect.top - height - 4)
        return pygame.Rect(self.rect.left, top, self.rect.width, height)

    def handle_event(self, event: pygame.event.Event, screen_height: int) -> bool:
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
            if self.open:
                self.hover_index = self._index_at(event.pos, screen_height)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.open = not self.open
                self.hover_index = -1
                return True
            if self.open:
                index = self._index_at(event.pos, screen_height)
                if index >= 0:
                    option = self.options[index]
                    self.selected = option.value
                    self.open = False
                    self.on_change(option.value)
                    return True
                self.open = False  # a click anywhere else dismisses the list
                return self.list_rect(screen_height).collidepoint(event.pos)
        elif event.type == pygame.MOUSEWHEEL and self.open:
            limit = max(0, len(self.options) - self.visible_rows)
            self.scroll = max(0, min(limit, self.scroll - event.y))
            return True
        elif event.type == pygame.KEYDOWN and self.open and event.key == pygame.K_ESCAPE:
            self.open = False
            return True
        return False

    def _index_at(self, position, screen_height: int) -> int:
        if not self.open:
            return -1
        rect = self.list_rect(screen_height)
        if not rect.collidepoint(position):
            return -1
        offset = (position[1] - rect.top - 4) // self.ROW_HEIGHT
        index = int(offset) + self.scroll
        if 0 <= index < len(self.options):
            return index
        return -1

    # ---------------------------------------------------------------- drawing

    def draw(self, surface: pygame.Surface, fonts: theme.Fonts) -> None:
        border = theme.ACCENT if (self.open or self.hovered) else theme.PANEL_BORDER_LIGHT
        theme.rounded_rect(surface, self.rect, theme.PANEL_RAISED, radius=7, border=1, border_colour=border)
        option = self.selected_option()
        label = option.label if option else self.placeholder
        colour = theme.TEXT if option else theme.TEXT_MUTED
        if option and option.colour:
            swatch = pygame.Rect(self.rect.left + 10, self.rect.centery - 6, 12, 12)
            pygame.draw.rect(surface, option.colour, swatch, border_radius=3)
            text_left = swatch.right + 9
        else:
            text_left = self.rect.left + 12
        rendered = fonts.body.render(theme.truncate(fonts.body, label, self.rect.width - 46), True, colour)
        surface.blit(rendered, rendered.get_rect(midleft=(text_left, self.rect.centery)))
        self._draw_chevron(surface)

    def _draw_chevron(self, surface: pygame.Surface) -> None:
        centre_x = self.rect.right - 16
        centre_y = self.rect.centery
        size = 4
        if self.open:
            points = [(centre_x - size, centre_y + 2), (centre_x + size, centre_y + 2), (centre_x, centre_y - 3)]
        else:
            points = [(centre_x - size, centre_y - 2), (centre_x + size, centre_y - 2), (centre_x, centre_y + 3)]
        pygame.draw.polygon(surface, theme.TEXT_SECONDARY, points)

    def draw_overlay(self, surface: pygame.Surface, fonts: theme.Fonts) -> None:
        """Draw the open list. Called after everything else, so it sits on top."""
        if not self.open or not self.options:
            return
        rect = self.list_rect(surface.get_height())
        shadow = rect.inflate(10, 10)
        shade = pygame.Surface(shadow.size, pygame.SRCALPHA)
        pygame.draw.rect(shade, (0, 0, 0, 110), shade.get_rect(), border_radius=12)
        surface.blit(shade, shadow.topleft)
        theme.rounded_rect(surface, rect, theme.PANEL_RAISED, radius=8, border=1, border_colour=theme.ACCENT_DIM)

        for row in range(self.visible_rows):
            index = row + self.scroll
            if index >= len(self.options):
                break
            option = self.options[index]
            row_rect = pygame.Rect(
                rect.left + 4, rect.top + 4 + row * self.ROW_HEIGHT, rect.width - 8, self.ROW_HEIGHT
            )
            if index == self.hover_index:
                theme.rounded_rect(surface, row_rect, theme.mix(theme.ACCENT, theme.PANEL, 0.7), radius=5)
            elif option.value == self.selected:
                theme.rounded_rect(surface, row_rect, theme.PANEL, radius=5)
            left = row_rect.left + 8
            if option.colour:
                swatch = pygame.Rect(left, row_rect.centery - 6, 12, 12)
                pygame.draw.rect(surface, option.colour, swatch, border_radius=3)
                left = swatch.right + 9
            label = fonts.body.render(
                theme.truncate(fonts.body, option.label, row_rect.width - (left - row_rect.left) - 70),
                True,
                theme.TEXT,
            )
            surface.blit(label, label.get_rect(midleft=(left, row_rect.centery)))
            if option.hint:
                hint = fonts.small.render(option.hint, True, theme.TEXT_MUTED)
                surface.blit(hint, hint.get_rect(midright=(row_rect.right - 8, row_rect.centery)))

        if len(self.options) > self.visible_rows:
            self._draw_scrollbar(surface, rect)

    def _draw_scrollbar(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        track = pygame.Rect(rect.right - 6, rect.top + 6, 3, rect.height - 12)
        pygame.draw.rect(surface, theme.PANEL_BORDER, track, border_radius=2)
        span = len(self.options)
        height = max(18, int(track.height * self.visible_rows / span))
        limit = max(1, span - self.visible_rows)
        offset = int((track.height - height) * (self.scroll / limit))
        thumb = pygame.Rect(track.left, track.top + offset, track.width, height)
        pygame.draw.rect(surface, theme.TEXT_MUTED, thumb, border_radius=2)


def battery_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fraction: float,
    fonts: theme.Fonts,
    *,
    show_text: bool = True,
    charging: bool = False,
) -> None:
    """A horizontal battery gauge with a terminal nub, like a device icon."""
    fraction = max(0.0, min(1.0, fraction))
    body = pygame.Rect(rect.left, rect.top, rect.width - 5, rect.height)
    theme.rounded_rect(surface, body, theme.PANEL, radius=4, border=1, border_colour=theme.PANEL_BORDER_LIGHT)
    nub = pygame.Rect(body.right + 1, rect.centery - rect.height // 5, 4, max(4, rect.height // 2.5))
    pygame.draw.rect(surface, theme.PANEL_BORDER_LIGHT, nub, border_radius=2)

    inner = body.inflate(-4, -4)
    filled = max(2, int(inner.width * fraction))
    colour = theme.CHARGING if charging else theme.battery_colour(fraction)
    pygame.draw.rect(surface, colour, pygame.Rect(inner.left, inner.top, filled, inner.height), border_radius=3)

    if show_text:
        label = f"{fraction * 100:.0f}%"
        rendered = fonts.small.render(label, True, theme.TEXT if fraction > 0.45 else theme.TEXT)
        surface.blit(rendered, rendered.get_rect(center=body.center))


def status_pill(
    surface: pygame.Surface,
    position: tuple[int, int],
    label: str,
    severity: str,
    fonts: theme.Fonts,
) -> pygame.Rect:
    colour = theme.SEVERITY.get(severity, theme.TEXT_SECONDARY)
    rendered = fonts.label.render(label.upper(), True, colour)
    rect = rendered.get_rect(topleft=(position[0] + 9, position[1] + 4))
    pill = pygame.Rect(position[0], position[1], rendered.get_width() + 18, rendered.get_height() + 8)
    theme.rounded_rect(surface, pill, theme.mix(colour, theme.PANEL, 0.82), radius=pill.height // 2,
                       border=1, border_colour=theme.mix(colour, theme.PANEL, 0.5))
    surface.blit(rendered, rect)
    return pill


class Toast:
    """A short-lived message that fades out in the corner of the map."""

    def __init__(self, message: str, severity: str = "info", lifetime: float = 3.2) -> None:
        self.message = message
        self.severity = severity
        self.lifetime = lifetime
        self.age = 0.0

    @property
    def done(self) -> bool:
        return self.age >= self.lifetime

    def update(self, delta: float) -> None:
        self.age += delta

    def alpha(self) -> int:
        remaining = self.lifetime - self.age
        if remaining < 0.6:
            return max(0, int(255 * remaining / 0.6))
        if self.age < 0.18:
            return int(255 * self.age / 0.18)
        return 255
