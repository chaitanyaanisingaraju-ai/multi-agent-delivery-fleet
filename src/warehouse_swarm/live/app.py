"""The live warehouse operations console.

A single window with four regions: a status bar across the top, the warehouse
floor, a fleet dock beneath it, and an inspector panel down the right-hand side.
The simulation ticks on its own clock, independently of the frame rate, and
robots are drawn interpolated between ticks so movement reads as motion rather
than as teleporting between cells.

The floor itself is drawn once into a cached surface -- shelving, aisle markings
and labels never change -- and only robots, routes and markers are redrawn each
frame. That is what keeps a 70x45 grid at 60 frames per second.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from ..environment import RobotStatus
from . import theme
from .operations import LiveWarehouse
from .widgets import Button, Dropdown, Option, Toast, battery_bar, status_pill

TOP_BAR_HEIGHT = 78
BOTTOM_BAR_HEIGHT = 54
DOCK_HEIGHT = 118
SIDEBAR_WIDTH = 418
GUTTER = 14

MIN_TICK_RATE = 1
MAX_TICK_RATE = 30


class LiveConsole:
    """Interactive, continuously running warehouse visualisation."""

    def __init__(
        self,
        warehouse: LiveWarehouse,
        *,
        tick_rate: float = 4.0,
        frame_rate: int = 60,
        window_size: tuple[int, int] | None = None,
    ) -> None:
        pygame.init()
        pygame.display.set_caption("Warehouse Operations Console - Energy-Aware Multi-Robot Swarm")

        self.warehouse = warehouse
        self.tick_rate = float(tick_rate)
        self.frame_rate = int(frame_rate)
        self.running = True
        self.paused = False
        self.show_routes = True
        self.show_labels = True
        self.selected_robot = 0

        self.width, self.height = window_size or self._preferred_window_size()
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.fonts = theme.Fonts()

        self._tick_accumulator = 0.0
        self._tick_interval = 1.0 / max(0.1, self.tick_rate)
        self._tick_progress = 1.0
        self.toasts: list[Toast] = []
        self._dock_hitboxes: list[tuple[int, pygame.Rect]] = []

        self._compute_layout()
        self._static_layer: pygame.Surface | None = None
        self._build_widgets()
        self.warehouse.log(None, "console started", "info")

    # ------------------------------------------------------------- geometry

    @staticmethod
    def _preferred_window_size() -> tuple[int, int]:
        """Fit the display without spilling off a laptop screen."""
        try:
            info = pygame.display.Info()
            available_width, available_height = info.current_w, info.current_h
        except pygame.error:  # pragma: no cover - headless
            available_width, available_height = 1600, 900
        width = max(1180, min(1720, available_width - 80))
        height = max(760, min(1000, available_height - 110))
        return width, height

    def _compute_layout(self) -> None:
        self.top_rect = pygame.Rect(GUTTER, GUTTER, self.width - 2 * GUTTER, TOP_BAR_HEIGHT)
        self.sidebar_rect = pygame.Rect(
            self.width - SIDEBAR_WIDTH - GUTTER,
            self.top_rect.bottom + GUTTER,
            SIDEBAR_WIDTH,
            self.height - self.top_rect.bottom - BOTTOM_BAR_HEIGHT - 3 * GUTTER,
        )
        content_width = self.sidebar_rect.left - 2 * GUTTER
        self.dock_rect = pygame.Rect(
            GUTTER,
            self.sidebar_rect.bottom - DOCK_HEIGHT,
            content_width,
            DOCK_HEIGHT,
        )
        self.map_rect = pygame.Rect(
            GUTTER,
            self.top_rect.bottom + GUTTER,
            content_width,
            self.dock_rect.top - self.top_rect.bottom - 2 * GUTTER,
        )
        self.bottom_rect = pygame.Rect(
            GUTTER, self.height - BOTTOM_BAR_HEIGHT - GUTTER, self.width - 2 * GUTTER, BOTTOM_BAR_HEIGHT
        )

        inner = self.map_rect.inflate(-20, -20)
        world = self.warehouse.warehouse
        self.scale = min(inner.width / world.width, inner.height / world.height)
        self.map_origin = (
            inner.left + (inner.width - world.width * self.scale) / 2,
            inner.top + (inner.height - world.height * self.scale) / 2,
        )

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        return (self.map_origin[0] + x * self.scale, self.map_origin[1] + y * self.scale)

    def to_grid(self, position: tuple[int, int]) -> tuple[int, int]:
        return (
            int((position[0] - self.map_origin[0]) // self.scale),
            int((position[1] - self.map_origin[1]) // self.scale),
        )

    def cell_rect(self, cell, inset: float = 0.0) -> pygame.Rect:
        left, top = self.to_screen(cell[0] + inset, cell[1] + inset)
        size = max(1.0, self.scale * (1 - 2 * inset))
        return pygame.Rect(int(left), int(top), int(size) + 1, int(size) + 1)

    # -------------------------------------------------------------- widgets

    def _robot_options(self) -> list[Option]:
        options = []
        for state in self.warehouse.states:
            stats = self.warehouse.stats[state.robot_id]
            options.append(
                Option(
                    value=str(state.robot_id),
                    label=f"Robot {state.robot_id + 1}",
                    hint=f"{state.battery_level:.0f}%  |  {stats.tasks_completed} jobs",
                    colour=theme.robot_colour(state.robot_id),
                )
            )
        return options

    def _location_options(self) -> list[Option]:
        options = []
        for location in self.warehouse.shelf_locations:
            options.append(Option(location.name, f"Shelf {location.name}", "storage", theme.SHELF_EDGE))
        for location in self.warehouse.dispatch_locations:
            options.append(Option(location.name, f"Dispatch {location.name}", "outbound", theme.DISPATCH))
        return options

    def _build_widgets(self) -> None:
        panel_left = self.sidebar_rect.left + 16
        panel_width = self.sidebar_rect.width - 32

        self.robot_dropdown = Dropdown(
            pygame.Rect(panel_left, self.sidebar_rect.top + 52, panel_width, 34),
            self._robot_options(),
            self._on_robot_selected,
            selected="0",
        )
        self.destination_dropdown = Dropdown(
            pygame.Rect(panel_left, 0, panel_width - 104, 32),
            self._location_options(),
            lambda value: None,
        )
        self.send_button = Button(
            pygame.Rect(panel_left + panel_width - 96, 0, 96, 32),
            "Send",
            self._on_send_clicked,
            accent=theme.ACCENT,
        )
        self.dropdowns = [self.robot_dropdown, self.destination_dropdown]

        bar = self.bottom_rect
        self.buttons: list[Button] = []
        x = bar.left + 14
        # The gap after "-" is where the speed readout is drawn, so the two
        # never overlap however wide the number gets.
        for label, callback, accent, width, trailing in (
            ("Pause", self._toggle_pause, theme.ACCENT, 92, 14),
            ("-", self._slower, theme.PANEL_BORDER_LIGHT, 36, 86),
            ("+", self._faster, theme.PANEL_BORDER_LIGHT, 36, 18),
            ("Routes", self._toggle_routes, theme.PANEL_BORDER_LIGHT, 88, 8),
            ("Labels", self._toggle_labels, theme.PANEL_BORDER_LIGHT, 88, 8),
        ):
            button = Button(pygame.Rect(x, bar.top + 11, width, 32), label, callback, accent=accent)
            self.buttons.append(button)
            x += width + trailing
        self.pause_button = self.buttons[0]
        self.speed_centre = self.buttons[1].rect.right + 43
        self.quit_button = Button(
            pygame.Rect(bar.right - 110, bar.top + 11, 96, 32),
            "Quit",
            self._quit,
            accent=theme.ALERT,
        )
        self.buttons.append(self.quit_button)

    # --------------------------------------------------------------- actions

    def _on_robot_selected(self, value: str) -> None:
        self.selected_robot = int(value)

    def _on_send_clicked(self) -> None:
        destination = self.destination_dropdown.selected
        if destination is None:
            return
        assignment = self.warehouse.reassign(self.selected_robot, destination)
        if assignment is None:
            self._toast(f"Robot {self.selected_robot + 1} cannot reach {destination}", "alert")
            return
        self._toast(f"Robot {self.selected_robot + 1} -> {assignment.location.description}", "good")

    def _toast(self, message: str, severity: str = "info") -> None:
        self.toasts.append(Toast(message, severity))
        if len(self.toasts) > 4:
            self.toasts.pop(0)

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_button.label = "Resume" if self.paused else "Pause"

    def _slower(self) -> None:
        self._set_tick_rate(self.tick_rate - (1 if self.tick_rate <= 6 else 2))

    def _faster(self) -> None:
        self._set_tick_rate(self.tick_rate + (1 if self.tick_rate < 6 else 2))

    def _set_tick_rate(self, value: float) -> None:
        self.tick_rate = max(MIN_TICK_RATE, min(MAX_TICK_RATE, value))
        self._tick_interval = 1.0 / self.tick_rate

    def _toggle_routes(self) -> None:
        self.show_routes = not self.show_routes

    def _toggle_labels(self) -> None:
        self.show_labels = not self.show_labels
        self._static_layer = None  # labels live in the cached floor

    def _quit(self) -> None:
        self.running = False

    def _select_next_robot(self, delta: int = 1) -> None:
        count = len(self.warehouse.states)
        self.selected_robot = (self.selected_robot + delta) % count
        self.robot_dropdown.selected = str(self.selected_robot)

    # ---------------------------------------------------------------- events

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return

        # Dropdowns take priority: an open list covers whatever is beneath it.
        for dropdown in self.dropdowns:
            if dropdown.handle_event(event, self.height):
                return
        for button in self.buttons + [self.send_button]:
            if button.handle_event(event):
                return

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and self.map_rect.collidepoint(event.pos):
                self._select_robot_at(event.pos)
            elif event.button == 1 and self.dock_rect.collidepoint(event.pos):
                self._select_robot_in_dock(event.pos)
            elif event.button == 3 and self.map_rect.collidepoint(event.pos):
                self._reassign_by_right_click(event.pos)
        elif event.type == pygame.KEYDOWN:
            self._handle_key(event)

    def _handle_key(self, event: pygame.event.Event) -> None:
        if event.key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
        elif event.key in (pygame.K_SPACE, pygame.K_p):
            self._toggle_pause()
        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
            self._faster()
        elif event.key == pygame.K_MINUS:
            self._slower()
        elif event.key == pygame.K_r:
            self._toggle_routes()
        elif event.key == pygame.K_l:
            self._toggle_labels()
        elif event.key == pygame.K_TAB:
            self._select_next_robot(-1 if event.mod & pygame.KMOD_SHIFT else 1)
        elif pygame.K_1 <= event.key <= pygame.K_9:
            index = event.key - pygame.K_1
            if index < len(self.warehouse.states):
                self.selected_robot = index
                self.robot_dropdown.selected = str(index)

    def _select_robot_at(self, position) -> None:
        cell = self.to_grid(position)
        best = None
        for state in self.warehouse.states:
            distance = abs(state.position[0] - cell[0]) + abs(state.position[1] - cell[1])
            if distance <= 1 and (best is None or distance < best[0]):
                best = (distance, state.robot_id)
        if best is not None:
            self.selected_robot = best[1]
            self.robot_dropdown.selected = str(best[1])

    def _select_robot_in_dock(self, position) -> None:
        for robot_id, rect in self._dock_hitboxes:
            if rect.collidepoint(position):
                self.selected_robot = robot_id
                self.robot_dropdown.selected = str(robot_id)
                return

    def _reassign_by_right_click(self, position) -> None:
        """Right-click a shelf or bay to send the selected robot straight there."""
        cell = self.to_grid(position)
        for location in self.warehouse.all_locations:
            if cell in location.cells or cell in location.access_points:
                self.destination_dropdown.selected = location.name
                self._on_send_clicked()
                return

    # ----------------------------------------------------------------- loop

    def run(self) -> None:
        try:
            while self.running:
                delta = self.clock.tick(self.frame_rate) / 1000.0
                for event in pygame.event.get():
                    self.handle_event(event)
                self._advance(delta)
                self._draw()
                pygame.display.flip()
        finally:
            pygame.quit()

    def _advance(self, delta: float) -> None:
        for toast in list(self.toasts):
            toast.update(delta)
            if toast.done:
                self.toasts.remove(toast)
        if self.paused:
            self._tick_progress = 1.0
            return
        self._tick_accumulator += delta
        stepped = 0
        while self._tick_accumulator >= self._tick_interval and stepped < 6:
            self.warehouse.step()
            self._tick_accumulator -= self._tick_interval
            stepped += 1
        self._tick_progress = min(1.0, self._tick_accumulator / self._tick_interval)

    # -------------------------------------------------------------- drawing

    def _draw(self) -> None:
        self.screen.fill(theme.BACKGROUND)
        self._draw_top_bar()
        self._draw_map()
        self._draw_dock()
        self._draw_sidebar()
        self._draw_bottom_bar()
        for dropdown in self.dropdowns:
            dropdown.draw_overlay(self.screen, self.fonts)

    # ..................................................... static floor layer

    def _render_static_layer(self) -> pygame.Surface:
        """Floor, shelving, stations and labels, drawn once and reused."""
        surface = pygame.Surface(self.map_rect.size, pygame.SRCALPHA)
        offset = (-self.map_rect.left, -self.map_rect.top)
        world = self.warehouse.warehouse

        def shifted(rect: pygame.Rect) -> pygame.Rect:
            return rect.move(offset)

        floor = pygame.Rect(
            *self.to_screen(0, 0),
            int(world.width * self.scale),
            int(world.height * self.scale),
        )
        theme.rounded_rect(surface, shifted(floor), theme.FLOOR, radius=6)

        # Aisle banding gives the eye a sense of depth without adding noise.
        for row in range(world.height):
            if row % 2 == 0:
                continue
            band = pygame.Rect(*self.to_screen(0, row), int(world.width * self.scale), int(self.scale) + 1)
            pygame.draw.rect(surface, theme.FLOOR_ALT, shifted(band))

        for x in range(world.width + 1):
            start = self.to_screen(x, 0)
            end = self.to_screen(x, world.height)
            pygame.draw.line(surface, theme.GRID_LINE, (start[0] + offset[0], start[1] + offset[1]),
                             (end[0] + offset[0], end[1] + offset[1]), 1)
        for y in range(world.height + 1):
            start = self.to_screen(0, y)
            end = self.to_screen(world.width, y)
            pygame.draw.line(surface, theme.GRID_LINE, (start[0] + offset[0], start[1] + offset[1]),
                             (end[0] + offset[0], end[1] + offset[1]), 1)

        self._draw_shelves(surface, offset)
        self._draw_dispatch_bays(surface, offset)
        pygame.draw.rect(surface, theme.PANEL_BORDER_LIGHT, shifted(floor), width=1, border_radius=6)
        return surface

    def _draw_shelves(self, surface: pygame.Surface, offset) -> None:
        depth = max(2, int(self.scale * 0.22))
        for location in self.warehouse.shelf_locations:
            xs = [cell[0] for cell in location.cells]
            ys = [cell[1] for cell in location.cells]
            left, top = self.to_screen(min(xs), min(ys))
            right, bottom = self.to_screen(max(xs) + 1, max(ys) + 1)
            block = pygame.Rect(int(left), int(top), int(right - left), int(bottom - top)).move(offset)

            # A darker face below the top surface reads as a solid rack.
            face = pygame.Rect(block.left, block.top + depth, block.width, block.height - depth)
            pygame.draw.rect(surface, theme.SHELF_FACE, face, border_radius=4)
            top_face = pygame.Rect(block.left, block.top, block.width, block.height - depth)
            pygame.draw.rect(surface, theme.SHELF_TOP, top_face, border_radius=4)
            pygame.draw.rect(surface, theme.SHELF_EDGE, top_face, width=1, border_radius=4)

            # Bay divisions along the rack.
            for row in range(min(ys) + 1, max(ys) + 1, 3):
                line_y = self.to_screen(0, row)[1] + offset[1]
                pygame.draw.line(
                    surface, theme.mix(theme.SHELF_TOP, theme.SHELF_FACE, 0.5),
                    (top_face.left + 3, line_y), (top_face.right - 3, line_y), 1,
                )

            if self.show_labels:
                plate = self.fonts.heading.render(location.name, True, theme.SHELF_LABEL)
                backing = plate.get_rect(center=top_face.center).inflate(14, 8)
                shade = pygame.Surface(backing.size, pygame.SRCALPHA)
                pygame.draw.rect(shade, (26, 18, 10, 190), shade.get_rect(), border_radius=5)
                surface.blit(shade, backing.topleft)
                surface.blit(plate, plate.get_rect(center=top_face.center))

    def _draw_dispatch_bays(self, surface: pygame.Surface, offset) -> None:
        for location in self.warehouse.dispatch_locations:
            cell = next(iter(location.cells))
            rect = self.cell_rect(cell, inset=0.04).move(offset)
            pygame.draw.rect(surface, theme.DISPATCH_DIM, rect, border_radius=4)
            pygame.draw.rect(surface, theme.DISPATCH, rect, width=2, border_radius=4)
            for index in range(3):
                line_y = rect.top + 5 + index * max(3, rect.height // 4)
                pygame.draw.line(surface, theme.DISPATCH, (rect.left + 4, line_y), (rect.right - 4, line_y), 1)
            if self.show_labels:
                label = self.fonts.label.render(location.name, True, theme.DISPATCH)
                # Bays sit against the right-hand wall, so their labels go on
                # the inside; otherwise they would hang off the floor.
                near_right_wall = cell[0] > self.warehouse.warehouse.width * 0.75
                anchor = (rect.left - 6, rect.centery) if near_right_wall else (rect.right + 6, rect.centery)
                placement = label.get_rect(midright=anchor) if near_right_wall else label.get_rect(midleft=anchor)
                shade = pygame.Surface(placement.inflate(8, 4).size, pygame.SRCALPHA)
                pygame.draw.rect(shade, (14, 18, 30, 205), shade.get_rect(), border_radius=4)
                surface.blit(shade, placement.inflate(8, 4).topleft)
                surface.blit(label, placement)

    # ....................................................... dynamic map layer

    def _draw_map(self) -> None:
        theme.panel(self.screen, self.map_rect, radius=12)
        if self._static_layer is None:
            self._static_layer = self._render_static_layer()
        self.screen.blit(self._static_layer, self.map_rect.topleft)

        self._draw_obstacles()
        self._draw_stations()
        if self.show_routes:
            self._draw_routes()
        self._draw_goal_markers()
        self._draw_robots()
        self._draw_toasts()
        self._draw_map_legend()

    def _draw_obstacles(self) -> None:
        world = self.warehouse.warehouse
        for obstacle in world.obstacles:
            for cell in obstacle.occupied_cells:
                rect = self.cell_rect(cell, inset=0.08)
                pygame.draw.rect(self.screen, theme.OBSTACLE, rect, border_radius=3)
        for obstacle in getattr(self.warehouse, "dynamic_obstacles", []):
            if obstacle.active:
                rect = self.cell_rect(obstacle.position, inset=0.06)
                pygame.draw.rect(self.screen, theme.OBSTACLE, rect, border_radius=4)

    def _draw_stations(self) -> None:
        pulse = 0.5 + 0.5 * abs((time.time() * 1.4) % 2.0 - 1.0)
        for station in self.warehouse.stations:
            rect = self.cell_rect(station.position, inset=0.05)
            occupied = station.charging_robot_id is not None
            base = theme.mix(theme.STATION_DIM, theme.STATION, pulse if occupied else 0.25)
            pygame.draw.rect(self.screen, base, rect, border_radius=5)
            pygame.draw.rect(self.screen, theme.STATION, rect, width=2, border_radius=5)
            self._draw_bolt(rect, theme.STATION if not occupied else (40, 30, 5))
            if self.show_labels:
                queue = len(station.queue)
                label = f"CS{station.station_id + 1}" + (f"  +{queue}" if queue else "")
                rendered = self.fonts.label.render(label, True, theme.STATION)
                anchor = (rect.centerx, rect.bottom + 3)
                backing = rendered.get_rect(midtop=anchor).inflate(8, 4)
                shade = pygame.Surface(backing.size, pygame.SRCALPHA)
                pygame.draw.rect(shade, (18, 16, 6, 210), shade.get_rect(), border_radius=4)
                self.screen.blit(shade, backing.topleft)
                self.screen.blit(rendered, rendered.get_rect(midtop=anchor))

    def _draw_bolt(self, rect: pygame.Rect, colour) -> None:
        cx, cy = rect.center
        unit = max(2.0, rect.height * 0.30)
        points = [
            (cx + unit * 0.18, cy - unit),
            (cx - unit * 0.52, cy + unit * 0.12),
            (cx - unit * 0.05, cy + unit * 0.12),
            (cx - unit * 0.22, cy + unit),
            (cx + unit * 0.55, cy - unit * 0.18),
            (cx + unit * 0.06, cy - unit * 0.18),
        ]
        pygame.draw.polygon(self.screen, colour, points)

    def _interpolated_position(self, state) -> tuple[float, float]:
        """Blend between the previous cell and the current one for smooth motion."""
        previous = state.previous_position or state.position
        progress = self._tick_progress
        return (
            previous[0] + (state.position[0] - previous[0]) * progress,
            previous[1] + (state.position[1] - previous[1]) * progress,
        )

    def _draw_routes(self) -> None:
        for state in self.warehouse.states:
            selected = state.robot_id == self.selected_robot
            route = self.warehouse.route_preview(state.robot_id, limit=200 if selected else 60)
            if len(route) < 2:
                continue
            colour = theme.robot_colour(state.robot_id)
            points = [self.to_screen(cell[0] + 0.5, cell[1] + 0.5) for cell in route]
            if selected:
                glow = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
                pygame.draw.lines(glow, theme.with_alpha(colour, 70), False, points, max(5, int(self.scale * 0.5)))
                self.screen.blit(glow, (0, 0))
                pygame.draw.lines(self.screen, colour, False, points, max(2, int(self.scale * 0.14)))
            else:
                faint = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
                pygame.draw.lines(faint, theme.with_alpha(colour, 46), False, points, max(1, int(self.scale * 0.1)))
                self.screen.blit(faint, (0, 0))

    def _draw_goal_markers(self) -> None:
        for state in self.warehouse.states:
            assignment = self.warehouse.assignments.get(state.robot_id)
            if assignment is None:
                continue
            colour = theme.robot_colour(state.robot_id)
            centre = self.to_screen(state.goal[0] + 0.5, state.goal[1] + 0.5)
            radius = max(4, int(self.scale * 0.3))
            selected = state.robot_id == self.selected_robot
            pygame.draw.circle(self.screen, colour, (int(centre[0]), int(centre[1])), radius, 2)
            pygame.draw.circle(self.screen, colour, (int(centre[0]), int(centre[1])), max(2, radius // 3))
            if selected:
                ring = radius + 4 + int(3 * abs((time.time() * 2) % 2 - 1))
                pygame.draw.circle(self.screen, colour, (int(centre[0]), int(centre[1])), ring, 1)
                flag = self.fonts.label.render(assignment.location.name, True, theme.TEXT_INVERSE)
                backing = flag.get_rect(midbottom=(centre[0], centre[1] - radius - 5)).inflate(10, 6)
                pygame.draw.rect(self.screen, colour, backing, border_radius=4)
                self.screen.blit(flag, flag.get_rect(center=backing.center))

    def _draw_robots(self) -> None:
        radius = max(5, int(self.scale * 0.38))
        for state in self.warehouse.states:
            x, y = self._interpolated_position(state)
            centre = self.to_screen(x + 0.5, y + 0.5)
            point = (int(centre[0]), int(centre[1]))
            colour = theme.robot_colour(state.robot_id)
            selected = state.robot_id == self.selected_robot

            if selected:
                halo = pygame.Surface((radius * 6, radius * 6), pygame.SRCALPHA)
                pygame.draw.circle(halo, theme.with_alpha(colour, 55), (radius * 3, radius * 3), radius * 2)
                self.screen.blit(halo, (point[0] - radius * 3, point[1] - radius * 3))

            body = pygame.Rect(0, 0, radius * 2, radius * 2)
            body.center = point
            pygame.draw.rect(self.screen, theme.mix(colour, (0, 0, 0), 0.45), body.move(0, 2), border_radius=radius // 2)
            pygame.draw.rect(self.screen, colour, body, border_radius=max(2, radius // 2))

            # A short bar on the leading edge shows the direction of travel.
            previous = state.previous_position or state.position
            dx = state.position[0] - previous[0]
            dy = state.position[1] - previous[1]
            if dx or dy:
                tip = (point[0] + dx * radius * 0.75, point[1] + dy * radius * 0.75)
                pygame.draw.circle(self.screen, theme.mix(colour, (255, 255, 255), 0.65),
                                   (int(tip[0]), int(tip[1])), max(1, radius // 3))

            if state.charging:
                pygame.draw.circle(self.screen, theme.CHARGING, point, radius + 4, 2)
                self._draw_bolt(body.inflate(-radius, -radius), theme.CHARGING)
            elif state.emergency_battery:
                pygame.draw.circle(self.screen, theme.ALERT, point, radius + 3, 2)
            elif state.queued_for_charge or state.assigned_station_id is not None:
                pygame.draw.circle(self.screen, theme.WARN, point, radius + 3, 1)
            elif state.status in (RobotStatus.BLOCKED, RobotStatus.WAITING):
                pygame.draw.circle(self.screen, theme.TEXT_MUTED, point, radius + 3, 1)

            if selected:
                pygame.draw.rect(self.screen, theme.TEXT, body.inflate(6, 6), width=2,
                                 border_radius=max(3, radius // 2))

            if self.show_labels and self.scale >= 11:
                label = self.fonts.tiny.render(str(state.robot_id + 1), True, theme.TEXT_INVERSE)
                self.screen.blit(label, label.get_rect(center=point))

            # A slim battery tick under each robot, so the fleet's energy state
            # is readable from the map without opening the inspector.
            gauge = pygame.Rect(point[0] - radius, point[1] + radius + 3, radius * 2, 3)
            pygame.draw.rect(self.screen, theme.PANEL_BORDER, gauge, border_radius=2)
            fraction = max(0.0, min(1.0, state.battery_level / max(1e-6, state.max_battery)))
            pygame.draw.rect(
                self.screen,
                theme.CHARGING if state.charging else theme.battery_colour(fraction),
                pygame.Rect(gauge.left, gauge.top, int(gauge.width * fraction), gauge.height),
                border_radius=2,
            )

    def _draw_toasts(self) -> None:
        y = self.map_rect.bottom - 18
        for toast in reversed(self.toasts):
            colour = theme.SEVERITY.get(toast.severity, theme.TEXT_SECONDARY)
            rendered = self.fonts.body.render(toast.message, True, theme.TEXT)
            box = rendered.get_rect(midbottom=(self.map_rect.centerx, y)).inflate(26, 16)
            layer = pygame.Surface(box.size, pygame.SRCALPHA)
            pygame.draw.rect(layer, (*theme.PANEL_RAISED, min(235, toast.alpha())), layer.get_rect(), border_radius=8)
            pygame.draw.rect(layer, (*colour, toast.alpha()), layer.get_rect(), width=1, border_radius=8)
            self.screen.blit(layer, box.topleft)
            rendered.set_alpha(toast.alpha())
            self.screen.blit(rendered, rendered.get_rect(center=box.center))
            y -= box.height + 8

    def _draw_map_legend(self) -> None:
        entries = (
            ("Shelf rack", theme.SHELF_TOP),
            ("Charging station", theme.STATION),
            ("Dispatch bay", theme.DISPATCH),
            ("Obstacle", theme.OBSTACLE),
        )
        x = self.map_rect.left + 16
        y = self.map_rect.top + 12
        for label, colour in entries:
            pygame.draw.rect(self.screen, colour, pygame.Rect(x, y + 3, 10, 10), border_radius=2)
            rendered = self.fonts.tiny.render(label, True, theme.TEXT_MUTED)
            self.screen.blit(rendered, (x + 16, y))
            x += 20 + rendered.get_width() + 18

    # ................................................................ top bar

    def _draw_top_bar(self) -> None:
        theme.panel(self.screen, self.top_rect, radius=12, raised=True)
        summary = self.warehouse.fleet_summary()

        theme.text(self.screen, self.fonts.title, "Warehouse Operations",
                   (self.top_rect.left + 20, self.top_rect.top + 12))
        controller = getattr(self.warehouse, "controller_name", "A* baseline")
        theme.text(self.screen, self.fonts.small, f"Controller: {controller}",
                   (self.top_rect.left + 22, self.top_rect.top + 45), theme.TEXT_SECONDARY)

        stranded = int(summary.get("stranded", 0))
        metrics = (
            ("JOBS DONE", f"{int(summary['tasks_completed'])}", theme.GOOD),
            ("JOBS / MIN", f"{summary['tasks_per_minute']:.1f}", theme.ACCENT),
            ("AVG BATTERY", f"{summary['average_battery']:.0f}%", theme.battery_colour(summary["average_battery"] / 100)),
            ("CHARGING", f"{int(summary['charging'])}", theme.CHARGING),
            ("QUEUED", f"{int(summary['queued'])}", theme.WARN),
            ("STRANDED", f"{stranded}", theme.ALERT if stranded else theme.TEXT_SECONDARY),
            ("RESCUES", f"{int(summary.get('rescues', 0))}", theme.WARN),
            ("TICKS", f"{int(summary['ticks'])}", theme.TEXT_SECONDARY),
        )
        width = 108
        x = self.top_rect.right - width * len(metrics) - 14
        for caption, value, colour in metrics:
            theme.text(self.screen, self.fonts.tiny, caption, (x + width // 2, self.top_rect.top + 14),
                       theme.TEXT_MUTED, align="center")
            theme.text(self.screen, self.fonts.heading, value, (x + width // 2, self.top_rect.top + 32),
                       colour, align="center")
            x += width

    # ............................................................... dock

    def _draw_dock(self) -> None:
        theme.panel(self.screen, self.dock_rect, radius=12)
        theme.text(self.screen, self.fonts.label, "FLEET",
                   (self.dock_rect.left + 16, self.dock_rect.top + 10), theme.TEXT_MUTED)

        states = self.warehouse.states
        count = len(states)
        available = self.dock_rect.width - 32
        # Every robot gets a chip. Past a dozen they wrap onto a second, more
        # compact row rather than silently falling off the end of the dock.
        rows = 1 if count <= 12 else 2
        per_row = -(-count // rows)
        gap = 8
        chip_width = max(58, (available - gap * (per_row - 1)) // per_row)
        chip_height = 62 if rows == 1 else 38
        compact = rows > 1 or chip_width < 72

        self._dock_hitboxes = []
        for index, state in enumerate(states):
            row, column = divmod(index, per_row)
            rect = pygame.Rect(
                self.dock_rect.left + 16 + column * (chip_width + gap),
                self.dock_rect.top + 32 + row * (chip_height + 6),
                chip_width,
                chip_height,
            )
            self._dock_hitboxes.append((state.robot_id, rect))
            selected = state.robot_id == self.selected_robot
            colour = theme.robot_colour(state.robot_id)
            theme.rounded_rect(
                self.screen, rect,
                theme.PANEL_RAISED if selected else theme.PANEL,
                radius=8, border=2 if selected else 1,
                border_colour=colour if selected else theme.PANEL_BORDER,
            )
            pygame.draw.rect(self.screen, colour, pygame.Rect(rect.left, rect.top, 4, rect.height),
                             border_top_left_radius=8, border_bottom_left_radius=8)

            label, severity = self.warehouse.robot_status_text(state.robot_id)
            dot = theme.SEVERITY.get(severity, theme.TEXT_MUTED)
            fraction = state.battery_level / max(1e-6, state.max_battery)
            gauge_colour = theme.CHARGING if state.charging else theme.battery_colour(fraction)

            theme.text(self.screen, self.fonts.subheading if not compact else self.fonts.small,
                       f"R{state.robot_id + 1}", (rect.left + 11, rect.top + (7 if not compact else 4)), theme.TEXT)
            pygame.draw.circle(self.screen, dot, (rect.right - 11, rect.top + (14 if not compact else 11)), 4)

            gauge = pygame.Rect(rect.left + 11, rect.bottom - (32 if not compact else 12),
                                rect.width - 22, 6 if not compact else 5)
            pygame.draw.rect(self.screen, theme.PANEL_BORDER, gauge, border_radius=3)
            pygame.draw.rect(self.screen, gauge_colour,
                             pygame.Rect(gauge.left, gauge.top, int(gauge.width * fraction), gauge.height),
                             border_radius=3)
            if not compact:
                # A chip is narrow, so the job is shown as an arrow and the
                # destination name -- "-> A3" rather than "Pick @ A3".
                assignment = self.warehouse.assignments.get(state.robot_id)
                task = f"-> {assignment.location.name}" if assignment else "idle"
                theme.text(self.screen, self.fonts.tiny,
                           theme.truncate(self.fonts.tiny, task, rect.width - 22),
                           (rect.left + 11, rect.bottom - 20), theme.TEXT_SECONDARY)

    # ............................................................. sidebar

    def _draw_sidebar(self) -> None:
        theme.panel(self.screen, self.sidebar_rect, radius=12)
        left = self.sidebar_rect.left + 16
        width = self.sidebar_rect.width - 32

        theme.text(self.screen, self.fonts.label, "ROBOT INSPECTOR",
                   (left, self.sidebar_rect.top + 16), theme.TEXT_MUTED)
        self.robot_dropdown.set_options(self._robot_options())
        self.robot_dropdown.selected = str(self.selected_robot)
        self.robot_dropdown.draw(self.screen, self.fonts)

        y = self.robot_dropdown.rect.bottom + 14
        y = self._draw_robot_card(left, y, width)
        y = self._draw_assignment_controls(left, y + 12, width)
        self._draw_event_log(left, y + 14, width)

    def _draw_robot_card(self, left: int, top: int, width: int) -> int:
        robot_id = self.selected_robot
        state = self.warehouse.states[robot_id]
        stats = self.warehouse.stats[robot_id]
        assignment = self.warehouse.assignments.get(robot_id)
        colour = theme.robot_colour(robot_id)

        card = pygame.Rect(left, top, width, 254)
        theme.rounded_rect(self.screen, card, theme.PANEL_RAISED, radius=10, border=1,
                           border_colour=theme.PANEL_BORDER)
        pygame.draw.rect(self.screen, colour, pygame.Rect(card.left, card.top, 4, card.height),
                         border_top_left_radius=10, border_bottom_left_radius=10)

        theme.text(self.screen, self.fonts.heading, f"Robot {robot_id + 1}", (card.left + 16, card.top + 12))
        label, severity = self.warehouse.robot_status_text(robot_id)
        status_pill(self.screen, (card.left + 16, card.top + 38), label, severity, self.fonts)

        fraction = state.battery_level / max(1e-6, state.max_battery)
        battery_bar(
            self.screen,
            pygame.Rect(card.right - 132, card.top + 14, 116, 22),
            fraction,
            self.fonts,
            charging=state.charging,
        )
        theme.text(self.screen, self.fonts.tiny,
                   f"{state.battery_level:.1f} / {state.max_battery:.0f} units",
                   (card.right - 16, card.top + 40), theme.TEXT_MUTED, align="right")

        rows = (
            ("Current job", assignment.label if assignment else "idle"),
            ("Destination", f"{assignment.location.description}" if assignment else "-"),
            ("Position", f"({state.position[0]}, {state.position[1]})  ->  ({state.goal[0]}, {state.goal[1]})"),
            ("Distance travelled", f"{stats.distance_travelled} cells"),
            ("Jobs completed", f"{stats.tasks_completed}"),
            ("Average job", f"{stats.average_task_steps:.0f} ticks" if stats.tasks_completed else "-"),
            ("Energy used", f"{stats.energy_used:.0f} units"),
            ("Charging sessions", f"{stats.charge_sessions}"),
            ("Power-unit rescues", f"{stats.rescues}"),
            ("Blocked / conflicts", f"{stats.conflicts}"),
            ("Utilisation", f"{stats.utilisation * 100:.0f}% moving"),
        )
        y = card.top + 70
        for caption, value in rows:
            theme.text(self.screen, self.fonts.small, caption, (card.left + 16, y), theme.TEXT_MUTED)
            theme.text(self.screen, self.fonts.small,
                       theme.truncate(self.fonts.small, value, width - 150),
                       (card.right - 16, y), theme.TEXT, align="right")
            y += 16
        return card.bottom

    def _draw_assignment_controls(self, left: int, top: int, width: int) -> int:
        box = pygame.Rect(left, top, width, 86)
        theme.rounded_rect(self.screen, box, theme.PANEL_RAISED, radius=10, border=1,
                           border_colour=theme.PANEL_BORDER)
        theme.text(self.screen, self.fonts.label, "REASSIGN TASK", (box.left + 16, box.top + 12), theme.TEXT_MUTED)

        self.destination_dropdown.rect.topleft = (box.left + 16, box.top + 34)
        self.destination_dropdown.rect.width = width - 136
        self.send_button.rect.topleft = (self.destination_dropdown.rect.right + 12, box.top + 34)
        self.send_button.rect.width = 92
        self.destination_dropdown.draw(self.screen, self.fonts)
        self.send_button.draw(self.screen, self.fonts)
        return box.bottom

    def _draw_event_log(self, left: int, top: int, width: int) -> None:
        height = self.sidebar_rect.bottom - top - 16
        if height < 60:
            return
        box = pygame.Rect(left, top, width, height)
        theme.rounded_rect(self.screen, box, theme.PANEL_RAISED, radius=10, border=1,
                           border_colour=theme.PANEL_BORDER)
        theme.text(self.screen, self.fonts.label, "ACTIVITY", (box.left + 16, box.top + 12), theme.TEXT_MUTED)

        rows = max(0, (height - 36) // 19)
        events = list(self.warehouse.events)[-rows:]
        y = box.top + 34
        for event in reversed(events):
            colour = theme.SEVERITY.get(event.severity, theme.TEXT_SECONDARY)
            who = f"R{event.robot_id + 1}" if event.robot_id is not None else "--"
            pygame.draw.circle(self.screen, colour, (box.left + 18, y + 7), 3)
            theme.text(self.screen, self.fonts.mono_small, f"{who:>3}", (box.left + 28, y), theme.TEXT_MUTED)
            theme.text(self.screen, self.fonts.small,
                       theme.truncate(self.fonts.small, event.message, width - 96),
                       (box.left + 58, y), theme.TEXT_SECONDARY)
            y += 19

    # ............................................................ bottom bar

    def _draw_bottom_bar(self) -> None:
        theme.panel(self.screen, self.bottom_rect, radius=12, raised=True)
        for button in self.buttons:
            button.draw(self.screen, self.fonts)

        theme.text(self.screen, self.fonts.small, f"{self.tick_rate:.0f} ticks/s",
                   (self.speed_centre, self.bottom_rect.top + 19), theme.TEXT_SECONDARY, align="center")

        for button, active in ((self.buttons[3], self.show_routes), (self.buttons[4], self.show_labels)):
            if active:
                pygame.draw.circle(self.screen, theme.GOOD, (button.rect.right - 11, button.rect.top + 8), 3)

        hint = "Click a robot or chip to select   |   Right-click a shelf to redirect it   |   SPACE pause   TAB next   +/- speed   ESC quit"
        theme.text(self.screen, self.fonts.small, hint,
                   (self.quit_button.rect.left - 16, self.bottom_rect.top + 19),
                   theme.TEXT_MUTED, align="right")


def run_console(
    warehouse: LiveWarehouse,
    tick_rate: float = 4.0,
    window_size: tuple[int, int] | None = None,
) -> None:
    LiveConsole(warehouse, tick_rate=tick_rate, window_size=window_size).run()
