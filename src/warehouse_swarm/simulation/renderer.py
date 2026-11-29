"""Readable Pygame renderer for the multi-robot warehouse demonstration."""

from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from ..environment import RobotStatus


class Renderer:
    """Render either the legacy Simulation or the Phase 6 coordinator."""

    def __init__(self, simulation, fps: int | None = None) -> None:
        pygame.init()
        self.simulation = simulation
        self.config = simulation.config
        self.fps = max(1, fps or self.config.render_fps)
        self.screen_width = 1280
        self.screen_height = 820
        self.sidebar_width = 310
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        pygame.display.set_caption("Warehouse Robot Swarm | Navigation and Charging")
        self.font = pygame.font.Font(None, 22)
        self.small_font = pygame.font.Font(None, 18)
        self.title_font = pygame.font.Font(None, 28)
        self.clock = pygame.time.Clock()
        self.paused = False
        self.running = True
        self.completed_visible = False
        self.colors = [(42, 113, 210), (31, 148, 136), (65, 105, 225), (44, 150, 80), (35, 125, 190)]
        self.shelf_color = (126, 87, 52)
        self.static_obstacle_color = (158, 104, 55)
        self.dynamic_obstacle_color = (231, 91, 44)
        self.goal_color = (55, 190, 91)
        self.station_color = (247, 202, 55)
        self.background_color = (22, 29, 38)
        self.zoom = 1.0

    @property
    def warehouse(self):
        return self.simulation.warehouse

    @property
    def is_coordinator(self) -> bool:
        return hasattr(self.simulation, "states") and hasattr(self.simulation, "get_station_states")

    def _map_geometry(self) -> tuple[float, float, float]:
        map_width = self.screen_width - self.sidebar_width - 24
        map_height = self.screen_height - 24
        scale = min(map_width / self.warehouse.width, map_height / self.warehouse.height) * self.zoom
        scale = max(5.0, min(scale, 32.0))
        offset_x = 12.0 + max(0.0, (map_width - self.warehouse.width * scale) / 2)
        offset_y = 12.0 + max(0.0, (map_height - self.warehouse.height * scale) / 2)
        return offset_x, offset_y, scale

    def _rect(self, cell: tuple[int, int], offset_x: float, offset_y: float, scale: float) -> pygame.Rect:
        return pygame.Rect(int(offset_x + cell[0] * scale), int(offset_y + cell[1] * scale), max(1, int(scale)), max(1, int(scale)))

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.MOUSEWHEEL:
                self.zoom = max(0.65, min(1.8, self.zoom + event.y * 0.08))
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key in (pygame.K_p, pygame.K_SPACE):
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.simulation.reset()
                    self.paused = False
                    self.completed_visible = False
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.fps = min(30, self.fps + 1)
                elif event.key == pygame.K_MINUS:
                    self.fps = max(1, self.fps - 1)
                elif event.key == pygame.K_n and self.paused and not self.completed_visible:
                    self._advance()

    def _advance(self) -> None:
        if self.is_coordinator:
            result = self.simulation.step()
            self.completed_visible = result.all_goals_completed
        else:
            self.simulation.step()
            self.completed_visible = self.simulation.metrics.completed_tasks >= len(self.simulation.tasks)
        if self.completed_visible and self.config.pause_on_completion:
            self.paused = True

    def draw(self) -> None:
        self.screen.fill(self.background_color)
        offset_x, offset_y, scale = self._map_geometry()
        map_rect = pygame.Rect(int(offset_x), int(offset_y), int(self.warehouse.width * scale), int(self.warehouse.height * scale))
        pygame.draw.rect(self.screen, (238, 235, 222), map_rect)
        for x in range(self.warehouse.width + 1):
            pygame.draw.line(self.screen, (218, 216, 207), (offset_x + x * scale, offset_y), (offset_x + x * scale, offset_y + self.warehouse.height * scale), 1)
        for y in range(self.warehouse.height + 1):
            pygame.draw.line(self.screen, (218, 216, 207), (offset_x, offset_y + y * scale), (offset_x + self.warehouse.width * scale, offset_y + y * scale), 1)
        for cell in self.warehouse.shelf_cells:
            pygame.draw.rect(self.screen, self.shelf_color, self._rect(cell, offset_x, offset_y, scale))
        for obstacle in self.warehouse.obstacles:
            for cell in obstacle.occupied_cells:
                pygame.draw.rect(self.screen, self.static_obstacle_color, self._rect(cell, offset_x, offset_y, scale))
        if self.is_coordinator:
            for obstacle in self.simulation.dynamic_obstacles:
                if obstacle.active:
                    pygame.draw.rect(self.screen, self.dynamic_obstacle_color, self._rect(obstacle.position, offset_x, offset_y, scale))
            self._draw_stations(offset_x, offset_y, scale)
            self._draw_coordinator_robots(offset_x, offset_y, scale)
        else:
            self._draw_legacy_robots(offset_x, offset_y, scale)
        self._draw_sidebar()
        pygame.display.flip()

    def _draw_stations(self, offset_x: float, offset_y: float, scale: float) -> None:
        for station in self.simulation.stations:
            rect = self._rect(station.position, offset_x, offset_y, scale)
            pygame.draw.rect(self.screen, self.station_color, rect, max(2, int(scale * 0.12)))
            pygame.draw.line(self.screen, self.station_color, rect.topleft, rect.bottomright, 2)
            pygame.draw.line(self.screen, self.station_color, rect.topright, rect.bottomleft, 2)
            label = self.small_font.render(f"S{station.station_id}", True, (75, 55, 5))
            self.screen.blit(label, label.get_rect(center=rect.center))

    def _draw_coordinator_robots(self, offset_x: float, offset_y: float, scale: float) -> None:
        for state in self.simulation.states:
            center = (int(offset_x + (state.position[0] + 0.5) * scale), int(offset_y + (state.position[1] + 0.5) * scale))
            color = self.colors[state.robot_id % len(self.colors)]
            fill = (71, 184, 96) if state.completed else (247, 202, 55) if state.charging else (242, 132, 38) if state.emergency_battery else color
            radius = max(5, int(min(scale * 0.38, 13)))
            pygame.draw.circle(self.screen, fill, center, radius)
            if state.queued_for_charge:
                pygame.draw.circle(self.screen, self.station_color, center, radius + 4, 2)
            if state.status in (RobotStatus.BLOCKED, RobotStatus.WAITING):
                pygame.draw.circle(self.screen, (236, 112, 44), center, radius + 3, 2)
            if state.charging:
                pygame.draw.circle(self.screen, (255, 245, 170), center, radius + 5, 2)
            goal_center = (int(offset_x + (state.goal[0] + 0.5) * scale), int(offset_y + (state.goal[1] + 0.5) * scale))
            pygame.draw.circle(self.screen, self.goal_color, goal_center, max(3, int(scale * 0.22)), 2)
            label = self.small_font.render(str(state.robot_id), True, (255, 255, 255))
            self.screen.blit(label, label.get_rect(center=(center[0], center[1] - radius - 8)))

    def _draw_legacy_robots(self, offset_x: float, offset_y: float, scale: float) -> None:
        for robot in self.warehouse.robots:
            center = (int(offset_x + (robot.position[0] + 0.5) * scale), int(offset_y + (robot.position[1] + 0.5) * scale))
            color = self.colors[robot.robot_id % len(self.colors)]
            if robot.destination:
                goal = (int(offset_x + (robot.destination[0] + 0.5) * scale), int(offset_y + (robot.destination[1] + 0.5) * scale))
                pygame.draw.circle(self.screen, self.goal_color, goal, max(3, int(scale * 0.22)), 2)
            pygame.draw.circle(self.screen, color, center, max(5, int(min(scale * 0.38, 13))))
            label = self.small_font.render(str(robot.robot_id), True, (255, 255, 255))
            self.screen.blit(label, label.get_rect(center=(center[0], center[1] - 12)))

    def _draw_sidebar(self) -> None:
        left = self.screen_width - self.sidebar_width
        pygame.draw.rect(self.screen, (31, 41, 53), (left, 0, self.sidebar_width, self.screen_height))
        metrics = self.simulation.get_metrics() if self.is_coordinator else {"total_steps": self.simulation.metrics.total_steps, "completed_tasks": self.simulation.metrics.completed_tasks, "total_robots": len(self.warehouse.robots), "total_collisions": self.simulation.metrics.collisions, "charging_robots": 0, "queued_robots": 0, "active_dynamic_obstacles": 0}
        lines = [
            ("WAREHOUSE SWARM", self.title_font), (f"Controller: {getattr(self.simulation, 'controller_name', 'A*')}", self.small_font),
            (f"Map: {self.warehouse.width} x {self.warehouse.height}", self.small_font),
            (f"Step: {metrics.get('total_steps', 0)}", self.small_font), (f"Robots: {metrics.get('total_robots', len(self.warehouse.robots))}", self.small_font),
            (f"Completed: {metrics.get('completed_tasks', 0)}", self.small_font), (f"Charging: {metrics.get('charging_robots', 0)}", self.small_font),
            (f"Queued: {metrics.get('queued_robots', 0)}", self.small_font), (f"Dynamic obstacles: {metrics.get('active_dynamic_obstacles', 0)}", self.small_font),
            (f"Collisions: {metrics.get('total_collisions', 0)}", self.small_font), (f"Render FPS: {self.fps}", self.small_font),
            (f"Status: {'COMPLETE' if self.completed_visible else 'PAUSED' if self.paused else 'RUNNING'}", self.font), ("", self.small_font),
            ("LEGEND", self.font), ("Brown  shelves/static", self.small_font), ("Blue   normal robots + IDs", self.small_font),
            ("Green  task goals", self.small_font), ("Yellow charging stations", self.small_font), ("Orange dynamic obstacles", self.small_font),
            ("Gold ring queued/charging", self.small_font), ("Orange ring blocked/waiting", self.small_font), ("", self.small_font),
            ("P/SPACE pause   N step", self.small_font), ("R reset   +/- speed", self.small_font), ("Mouse wheel zoom", self.small_font), ("ESC exit", self.small_font),
        ]
        y = 18
        for text, font in lines:
            if text:
                self.screen.blit(font.render(text, True, (235, 240, 245)), (left + 16, y))
            y += 25 if font is self.title_font else 22
        if self.completed_visible:
            self.screen.blit(self.title_font.render("ALL TASKS COMPLETE", True, (93, 220, 120)), (left + 16, self.screen_height - 70))

    def run(self) -> None:
        try:
            while self.running:
                self.handle_events()
                if not self.paused and not self.completed_visible:
                    self._advance()
                self.draw()
                self.clock.tick(self.fps)
        finally:
            pygame.quit()
