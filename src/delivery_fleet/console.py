"""Warehouse fleet operations console (Pygame).

One window, four regions: a status bar across the top, the warehouse floor, a
fleet dock beneath it, and a tabbed panel down the right-hand side.

``Robot`` tab       inspect one robot and command it: send it anywhere, hand it
                    a specific order, send it to charge, break it or repair it.
``Operations`` tab  run the shift: swap the controller or the allocation
                    protocol while the fleet is moving, change the scenario or
                    the fleet size, add orders, block aisles, and watch the
                    open-order queue.

The simulation ticks on its own clock, independently of the frame rate, and
robots are drawn interpolated between ticks.  Racks, lane markings and labels
never change, so they are drawn once into a cached surface.
"""

from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame

from . import theme
from .floor import AISLE_LETTERS, ZONE_NAMES, FloorConfig, WarehouseFloor
from .policy import make_controllers
from .rollout import scenario_configs
from .sim import (CHARGING, FAILED, IDLE, OPEN, PRIORITY_NAMES, QUEUED, TO_CHARGER, TO_DROPOFF, TO_PICKUP,
                  TO_STATION, FleetSim, SimConfig)
from .trainer import load_team
from .widgets import Button, Dropdown, Option, Toast, battery_bar, status_pill

TOP_BAR_HEIGHT = 78
BOTTOM_BAR_HEIGHT = 54
DOCK_HEIGHT = 108
SIDEBAR_WIDTH = 418
GUTTER = 14
MIN_TICK_RATE, MAX_TICK_RATE = 1, 60

PRIORITY_COLOURS = ((148, 163, 184), theme.WARN, theme.ALERT)
DOCK_COLOUR, DOCK_DIM = (45, 212, 191), (18, 74, 70)
LANE = (31, 39, 51)
LANE_MAIN = (35, 44, 58)
EVENT_SEVERITY = {"deliver": "good", "urgent": "alert", "fail": "alert", "repair": "info", "escalate": "warn",
                  "waste": "warn", "order": "info", "operator": "operator"}
SEVERITY = dict(theme.SEVERITY, operator=theme.ACCENT)
SCENARIO_LABELS = {"normal": "Normal shift", "rush": "Congested aisles", "breakdowns": "Frequent breakdowns",
                   "surge": "Order surge"}
NICE = {"ccem_rl": "CCEM-RL", "ccem": "CCEM", "cem_rl": "CEM-RL", "cem": "CEM", "dqn": "DQN"}
STATUS = {IDLE: ("Idle", "info"), TO_PICKUP: ("To pickup", "good"), TO_DROPOFF: ("Delivering", "good"),
          TO_CHARGER: ("To charger", "warn"), TO_STATION: ("Repositioning", "info"), QUEUED: ("Queued", "warn"),
          CHARGING: ("Charging", "charging"), FAILED: ("Down", "alert")}


def traffic_colour(mult: float):
    amount = min(1.0, max(0.0, (mult - 1.6) / 2.4))
    return theme.mix(theme.WARN, theme.ALERT, amount)


class Console:
    """Interactive, continuously running warehouse-fleet visualisation."""

    def __init__(self, model_dir: Path, sim_config: SimConfig | None = None, floor_config: FloorConfig | None = None,
                 *, seed: int = 21, size: tuple[int, int] | None = None, tick_rate: float = 8.0,
                 controller: str | None = None, scenario: str = "normal") -> None:
        pygame.init()
        pygame.display.set_caption("Warehouse Fleet Operations - Coevolutionary Multi-Robot Delivery")
        self.floor = WarehouseFloor(floor_config or FloorConfig())
        self.base_cfg = sim_config or SimConfig()
        self.n_robots = self.base_cfg.n_robots
        self.scenario = scenario
        self.seed, self.shift = seed, 1
        self.tick_rate = float(tick_rate)
        self.running, self.paused = True, False
        self.show_routes = self.show_labels = self.show_traffic = self.show_orders = True
        self.block_mode = False
        self.selected = 0
        self.tab = "robot"

        self.options = self._discover_controllers(Path(model_dir))
        self.option = 0
        if controller:
            for index, option in enumerate(self.options):
                if controller.lower() in (option["key"], option["label"].lower()):
                    self.option = index
        self.protocol = self.options[self.option]["protocol"]

        self.width, self.height = size or self._preferred_window_size()
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.fonts = theme.Fonts()
        self.toasts: list[Toast] = []
        self._dock_hitboxes: list[tuple[int, pygame.Rect]] = []
        self._order_hitboxes: list[tuple[int, pygame.Rect]] = []
        self._paths: dict[tuple[int, int], list[int]] = {}
        self._static_layer: pygame.Surface | None = None
        self._overlay: pygame.Surface | None = None
        self._tick_accumulator = 0.0
        self._tick_progress = 1.0
        self.summary = None

        self._compute_layout()
        self.reset(announce=False)
        self._build_widgets()

    # ---------------------------------------------------------------- setup
    def _discover_controllers(self, model_dir: Path) -> list[dict]:
        order = ["ccem_rl_cooperative", "ccem_rl_mixed", "ccem_rl_competitive", "ccem_cooperative",
                 "cem_rl_cooperative", "cem_cooperative", "dqn_cooperative"]
        found = {p.stem.replace("fleet_", ""): p for p in sorted(model_dir.glob("fleet_*.npz"))}
        options = []
        for name in order + [n for n in found if n not in order]:
            if name not in found:
                continue
            try:
                genomes, spec, meta = load_team(found[name])
                make_controllers("neural", 1, genomes, spec)
            except Exception:
                continue
            method, mode = meta.get("method", name), meta.get("mode", "cooperative")
            options.append(dict(key=name, label=f"{NICE.get(method, method)} - {mode}", kind="neural", genomes=genomes,
                                spec=spec, protocol=meta.get("protocol", "auction"), learned=True))
        options.append(dict(key="dispatch", label="Dispatcher (hand-tuned)", kind="dispatch", protocol="auction", learned=False))
        options.append(dict(key="greedy", label="Greedy nearest", kind="greedy", protocol="race", learned=False))
        options.append(dict(key="random", label="Random", kind="random", protocol="auction", learned=False))
        return options

    def _controllers(self, count: int):
        option = self.options[self.option]
        return make_controllers(option["kind"], count, option.get("genomes"), option.get("spec"), seed=self.seed)

    def reset(self, announce: bool = True) -> None:
        """Start the current shift again with the current settings."""
        base = replace(self.base_cfg, n_robots=self.n_robots, protocol=self.protocol)
        if self.n_robots != self.base_cfg.n_robots:        # keep the workload per robot constant
            base = replace(base, arrival_rate=base.arrival_rate * self.n_robots / self.base_cfg.n_robots)
        cfg, traffic = scenario_configs(base, self.scenario)
        self.sim = FleetSim(self.floor, cfg, self._controllers(cfg.n_robots), seed=self.seed + self.shift,
                            traffic_config=traffic, log_events=True)
        self.selected = min(self.selected, cfg.n_robots - 1)
        self.previous = [self._robot_world(r) for r in self.sim.robots]
        self.current = list(self.previous)
        self.summary = None
        self._tick_accumulator, self._tick_progress = 0.0, 1.0
        if announce:
            self.sim._event("operator", f"Shift {self.shift} started: {SCENARIO_LABELS[self.scenario].lower()}")

    # ------------------------------------------------------------- geometry
    @staticmethod
    def _preferred_window_size() -> tuple[int, int]:
        try:
            info = pygame.display.Info()
            available_width, available_height = info.current_w, info.current_h
        except pygame.error:  # pragma: no cover - headless
            available_width, available_height = 1600, 900
        return max(1180, min(1720, available_width - 80)), max(760, min(1000, available_height - 110))

    def _compute_layout(self) -> None:
        self.top_rect = pygame.Rect(GUTTER, GUTTER, self.width - 2 * GUTTER, TOP_BAR_HEIGHT)
        self.sidebar_rect = pygame.Rect(self.width - SIDEBAR_WIDTH - GUTTER, self.top_rect.bottom + GUTTER, SIDEBAR_WIDTH,
                                        self.height - self.top_rect.bottom - BOTTOM_BAR_HEIGHT - 3 * GUTTER)
        content_width = self.sidebar_rect.left - 2 * GUTTER
        self.dock_rect = pygame.Rect(GUTTER, self.sidebar_rect.bottom - DOCK_HEIGHT, content_width, DOCK_HEIGHT)
        self.map_rect = pygame.Rect(GUTTER, self.top_rect.bottom + GUTTER, content_width,
                                    self.dock_rect.top - self.top_rect.bottom - 2 * GUTTER)
        self.bottom_rect = pygame.Rect(GUTTER, self.height - BOTTOM_BAR_HEIGHT - GUTTER, self.width - 2 * GUTTER,
                                       BOTTOM_BAR_HEIGHT)
        # World bounds leave room outside the aisles for docks, packing stations and chargers.
        width, height = self.floor.extent
        self.world = (-3.4, -3.3, width + 3.4, height + 3.3)
        inner = self.map_rect.inflate(-16, -40)
        inner.top += 12
        span_x, span_y = self.world[2] - self.world[0], self.world[3] - self.world[1]
        self.scale = min(inner.width / span_x, inner.height / span_y)
        self.origin = (inner.left + (inner.width - span_x * self.scale) / 2,
                       inner.top + (inner.height - span_y * self.scale) / 2)

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        return (self.origin[0] + (x - self.world[0]) * self.scale, self.origin[1] + (y - self.world[1]) * self.scale)

    def node_screen(self, node: int) -> tuple[float, float]:
        return self.to_screen(*self.floor.pos[node])

    def pad_centre(self, node: int) -> tuple[float, float]:
        """World position of the pad drawn beside a station, dock or charger."""
        x, y = self.floor.pos[node]
        floor = self.floor
        if node in floor.stations:
            return x, y + 1.9
        if node in floor.docks:
            return x, y - 1.9
        if node in floor.chargers:
            return (x - 2.0, y) if x < floor.extent[0] / 2 else (x + 2.0, y)
        return x, y

    def _robot_world(self, robot) -> np.ndarray:
        pos = self.floor.pos
        if robot.edge >= 0:
            start, end = pos[robot.frm], pos[robot.to]
            delta = end - start
            fraction = min(1.0, robot.prog / self.floor.length[robot.edge])
            normal = np.array([-delta[1], delta[0]]) / (np.hypot(*delta) + 1e-9)
            return start + delta * fraction + normal * 0.34          # keep to the right-hand lane
        here = [o for o in self.sim.robots if o.edge < 0 and o.node == robot.node]
        if len(here) > 1:
            angle = 2 * math.pi * here.index(robot) / len(here) - math.pi / 2
            return pos[robot.node] + 0.5 * np.array([math.cos(angle), math.sin(angle)])
        return pos[robot.node].copy()

    def _path(self, start: int, target: int) -> list[int]:
        key = (start, target)
        path = self._paths.get(key)
        if path is None:
            if len(self._paths) > 6000:
                self._paths.clear()
            path = self._paths[key] = self.floor.shortest_path(start, target)
        return path

    # -------------------------------------------------------------- options
    def _robot_options(self) -> list[Option]:
        return [Option(str(r.id), f"Robot {r.id + 1}", f"{max(0.0, r.battery):.0f}%  |  {r.delivered} done",
                       theme.robot_colour(r.id)) for r in self.sim.robots]

    def _destination_options(self) -> list[Option]:
        floor = self.floor
        options = [Option(str(n), floor.place(n), "packing", theme.DISPATCH) for n in floor.stations]
        options += [Option(str(n), floor.place(n), "receiving", DOCK_COLOUR) for n in floor.docks]
        options += [Option(str(n), floor.place(n), "charging", theme.STATION) for n in floor.chargers]
        options += [Option(str(n), f"Shelf {floor.place(n)}", ZONE_NAMES[floor.zone[n]], theme.SHELF_EDGE)
                    for n in floor.shelves]
        return options

    def _order_options(self) -> list[Option]:
        sim = self.sim
        orders = sorted(sim.open, key=lambda p: (-p.priority, p.deadline))
        return [Option(str(p.id), f"P{p.id}  {sim.place(p.pickup)} > {sim.place(p.drop)}", PRIORITY_NAMES[p.priority],
                       PRIORITY_COLOURS[p.priority]) for p in orders]

    def _pickup_options(self) -> list[Option]:
        floor = self.floor
        options = [Option("shelf", "Pick from a random shelf", "to packing", theme.SHELF_EDGE)]
        options += [Option(str(n), f"Put-away from {floor.place(n)}", "to a shelf", DOCK_COLOUR) for n in floor.docks]
        options += [Option(str(n), f"Pick from shelf {floor.place(n)}", "to packing", theme.SHELF_EDGE)
                    for n in floor.shelves]
        return options

    # -------------------------------------------------------------- widgets
    def _build_widgets(self) -> None:
        left = self.sidebar_rect.left + 16
        width = self.sidebar_rect.width - 32
        top = self.sidebar_rect.top + 12
        half = (width - 8) // 2
        self.tab_buttons = {
            "robot": Button(pygame.Rect(left, top, half, 30), "Robot", lambda: self._set_tab("robot")),
            "ops": Button(pygame.Rect(left + half + 8, top, width - half - 8, 30), "Operations",
                          lambda: self._set_tab("ops")),
        }
        self.content_top = top + 42
        blank = pygame.Rect(left, 0, width, 32)

        # ---- robot tab
        self.robot_dropdown = Dropdown(pygame.Rect(left, self.content_top, width, 34), self._robot_options(),
                                       lambda value: setattr(self, "selected", int(value)), selected="0")
        self.destination_dropdown = Dropdown(blank.copy(), self._destination_options(), lambda value: None)
        self.send_button = Button(blank.copy(), "Send", self._send_selected, accent=theme.ACCENT)
        self.order_dropdown = Dropdown(blank.copy(), self._order_options(), lambda value: None,
                                       placeholder="No open orders")
        self.assign_button = Button(blank.copy(), "Assign", self._assign_selected, accent=theme.ACCENT)
        self.charge_button = Button(blank.copy(), "Send to charger", self._charge_selected, accent=theme.CHARGING)
        self.fail_button = Button(blank.copy(), "Break down", self._fail_selected, accent=theme.ALERT)

        # ---- operations tab
        self.controller_dropdown = Dropdown(
            blank.copy(), [Option(o["key"], o["label"], "learned" if o["learned"] else "baseline",
                                  theme.ACCENT if o["learned"] else theme.WARN) for o in self.options],
            self._on_controller, selected=self.options[self.option]["key"])
        self.protocol_dropdown = Dropdown(
            blank.copy(), [Option("auction", "Cooperative auction", "claims", theme.GOOD),
                           Option("race", "Competitive race", "no claims", theme.ALERT)],
            self._on_protocol, selected=self.protocol)
        self.scenario_dropdown = Dropdown(blank.copy(), [Option(k, v) for k, v in SCENARIO_LABELS.items()],
                                          self._on_scenario, selected=self.scenario)
        sizes = sorted({4, 6, 8, 10, 12, 16, self.n_robots})
        self.robots_dropdown = Dropdown(blank.copy(), [Option(str(n), f"{n} robots") for n in sizes],
                                        self._on_fleet_size, selected=str(self.n_robots))
        self.restart_button = Button(blank.copy(), "Restart", self._restart, accent=theme.PANEL_BORDER_LIGHT)
        self.next_button = Button(blank.copy(), "Next shift", self._next_shift, accent=theme.GOOD)
        self.pickup_dropdown = Dropdown(blank.copy(), self._pickup_options(), lambda value: None, selected="shelf")
        self.priority_dropdown = Dropdown(
            blank.copy(), [Option(str(i), name.capitalize(), colour=PRIORITY_COLOURS[i])
                           for i, name in enumerate(PRIORITY_NAMES)], lambda value: None, selected="2")
        self.add_button = Button(blank.copy(), "Add", self._add_order, accent=theme.ACCENT)
        self.surge_button = Button(blank.copy(), "Surge +8", self._surge, accent=theme.WARN)
        self.block_button = Button(blank.copy(), "Block aisle", self._toggle_block_mode, accent=theme.OBSTACLE)
        self.clear_button = Button(blank.copy(), "Clear blocks", self._clear_blocks, accent=theme.PANEL_BORDER_LIGHT)

        self.tab_dropdowns = {
            "robot": [self.robot_dropdown, self.destination_dropdown, self.order_dropdown],
            "ops": [self.controller_dropdown, self.protocol_dropdown, self.scenario_dropdown, self.robots_dropdown,
                    self.pickup_dropdown, self.priority_dropdown],
        }
        self.tab_widgets = {
            "robot": [self.send_button, self.assign_button, self.charge_button, self.fail_button],
            "ops": [self.restart_button, self.next_button, self.add_button, self.surge_button, self.block_button,
                    self.clear_button],
        }

        # ---- bottom bar
        bar = self.bottom_rect
        self.buttons: list[Button] = []
        x = bar.left + 14
        # The gap after "-" is where the speed readout is drawn.
        for label, callback, accent, w, trailing in (
            ("Pause", self._toggle_pause, theme.ACCENT, 92, 14),
            ("-", self._slower, theme.PANEL_BORDER_LIGHT, 36, 86),
            ("+", self._faster, theme.PANEL_BORDER_LIGHT, 36, 18),
            ("Routes", lambda: self._toggle("show_routes"), theme.PANEL_BORDER_LIGHT, 84, 8),
            ("Labels", lambda: self._toggle("show_labels"), theme.PANEL_BORDER_LIGHT, 84, 8),
            ("Traffic", lambda: self._toggle("show_traffic"), theme.PANEL_BORDER_LIGHT, 84, 8),
            ("Orders", lambda: self._toggle("show_orders"), theme.PANEL_BORDER_LIGHT, 84, 8),
        ):
            self.buttons.append(Button(pygame.Rect(x, bar.top + 11, w, 32), label, callback, accent=accent))
            x += w + trailing
        self.pause_button = self.buttons[0]
        self.speed_centre = self.buttons[1].rect.right + 43
        self.hint_left = x + 8
        self.quit_button = Button(pygame.Rect(bar.right - 96, bar.top + 11, 82, 32), "Quit", self._quit,
                                  accent=theme.ALERT)
        self.buttons.append(self.quit_button)

    def _set_tab(self, tab: str) -> None:
        for dropdown in self.tab_dropdowns[self.tab]:
            dropdown.open = False
        self.tab = tab

    # --------------------------------------------------------------- actions
    def _toast(self, message: str, severity: str = "info") -> None:
        self.toasts.append(Toast(message, severity))
        if len(self.toasts) > 4:
            self.toasts.pop(0)

    def _robot(self):
        return self.sim.robots[self.selected]

    def _refused(self, robot) -> bool:
        reason = self.sim.can_command(robot)
        if reason:
            self._toast(f"Robot {robot.id + 1} cannot be redirected: {reason}", "alert")
        return bool(reason)

    def _send_selected(self, node: int | None = None) -> None:
        robot = self._robot()
        if node is None:
            if self.destination_dropdown.selected is None:
                return
            node = int(self.destination_dropdown.selected)
        if self._refused(robot):
            return
        self.sim.send(robot, node)
        self._toast(f"Robot {robot.id + 1} -> {self.sim.place(node)}", "good")

    def _assign_selected(self, order_id: int | None = None) -> None:
        robot, sim = self._robot(), self.sim
        if order_id is None:
            if self.order_dropdown.selected is None:
                self._toast("There is no open order to assign", "warn")
                return
            order_id = int(self.order_dropdown.selected)
        package = sim.packages[order_id] if 0 <= order_id < len(sim.packages) else None
        if package is None or package.status != OPEN:
            self._toast("That order is no longer open", "warn")
            return
        if self._refused(robot):
            return
        sim.assign_package(robot, package)
        self._toast(f"Robot {robot.id + 1} takes P{package.id} ({PRIORITY_NAMES[package.priority]})", "good")

    def _charge_selected(self) -> None:
        robot = self._robot()
        if robot.state in (QUEUED, CHARGING):
            self._toast(f"Robot {robot.id + 1} is already at a charger", "warn")
        elif not self._refused(robot):
            self.sim.send_to_charger(robot)
            self._toast(f"Robot {robot.id + 1} -> charger", "good")

    def _fail_selected(self) -> None:
        robot, sim = self._robot(), self.sim
        if sim.done:
            return
        if robot.state == FAILED:
            sim.repair(robot)
            self._toast(f"Robot {robot.id + 1} repaired", "good")
        else:
            sim.fail(robot, "breakdown")
            self._toast(f"Robot {robot.id + 1} taken out of service", "alert")

    def _on_controller(self, key: str) -> None:
        self.option = next(i for i, o in enumerate(self.options) if o["key"] == key)
        option = self.options[self.option]
        self.sim.controllers = self._controllers(self.sim.n)
        self.sim._event("operator", f"Controller -> {option['label']}")
        self._toast(f"Controller: {option['label']}", "info")
        if option["protocol"] != self.protocol:
            self._on_protocol(option["protocol"])

    def _on_protocol(self, protocol: str) -> None:
        self.protocol = protocol
        self.protocol_dropdown.selected = protocol
        self.sim.cfg = replace(self.sim.cfg, protocol=protocol)
        label = "cooperative auction" if protocol == "auction" else "competitive race"
        self.sim._event("operator", f"Protocol -> {label}")
        self._toast(f"Protocol: {label}", "info")

    def _cycle_controller(self, step: int = 1) -> None:
        key = self.options[(self.option + step) % len(self.options)]["key"]
        self.controller_dropdown.selected = key
        self._on_controller(key)

    def _on_scenario(self, name: str) -> None:
        self.scenario = name
        self.reset()
        self._toast(f"Scenario: {SCENARIO_LABELS[name]} - shift restarted", "info")

    def _on_fleet_size(self, value: str) -> None:
        self.n_robots = int(value)
        self.reset()
        self.robot_dropdown.set_options(self._robot_options())
        self._toast(f"Fleet size: {value} robots - shift restarted", "info")

    def _restart(self) -> None:
        self.reset()
        self._toast(f"Shift {self.shift} restarted", "info")

    def _next_shift(self) -> None:
        self.shift += 1
        self.reset()
        self._toast(f"Shift {self.shift}", "info")

    def _new_order(self, pickup: int | None, priority: int):
        floor, sim = self.floor, self.sim
        rng = np.random.default_rng([sim.t, len(sim.packages), 97])
        if pickup is None:
            pickup = int(rng.choice(floor.shelves, p=floor.shelf_weight))
        if pickup in floor.docks:
            drop = int(rng.choice(floor.shelves))
        else:
            drop = int(rng.choice(floor.stations))
        return sim.add_package(pickup, drop, priority)

    def _add_order(self) -> None:
        if self.sim.done:
            return
        value = self.pickup_dropdown.selected
        priority = int(self.priority_dropdown.selected or 2)
        package = self._new_order(None if value in (None, "shelf") else int(value), priority)
        self._toast(f"{PRIORITY_NAMES[priority].capitalize()} order P{package.id} at {self.sim.place(package.pickup)}",
                    "alert" if priority == 2 else "info")

    def _order_at(self, node: int) -> None:
        """Urgent order at the shelf or dock nearest to ``node``."""
        floor = self.floor
        if self.sim.done:
            return
        if node not in floor.shelves and node not in floor.docks:
            node = min(floor.shelves + floor.docks, key=lambda n: floor.dist[node, n])
        package = self._new_order(node, 2)
        self._toast(f"Urgent order P{package.id} at {self.sim.place(node)}", "alert")

    def _surge(self) -> None:
        sim = self.sim
        if sim.done:
            return
        rng = np.random.default_rng([sim.t, 211])
        for _ in range(8):
            pickup, drop = self.floor.sample_order(rng, sim.cfg.outbound_fraction)
            sim.add_package(pickup, drop, int(rng.choice(3, p=sim.cfg.priority_probs)))
        self._toast("Order surge: 8 new orders", "warn")

    def _toggle_block_mode(self) -> None:
        self.block_mode = not self.block_mode
        if self.block_mode:
            self._toast("Click an aisle on the floor to block it", "warn")

    def _block_at(self, position) -> None:
        floor, sim = self.floor, self.sim
        if sim.done:
            return
        mid = (floor.pos[floor.edge_u] + floor.pos[floor.edge_v]) / 2
        points = np.array([self.to_screen(*p) for p in mid])
        edge = int(np.hypot(points[:, 0] - position[0], points[:, 1] - position[1]).argmin())
        sim.traffic.add_incident(edge, sim.t, severity=4.5, duration=150)
        a, b = sim.place(int(floor.edge_u[edge])), sim.place(int(floor.edge_v[edge]))
        sim._event("urgent", f"Aisle {a}-{b} blocked by operator")
        self._toast(f"Aisle {a}-{b} blocked", "alert")

    def _clear_blocks(self) -> None:
        count = self.sim.traffic.clear_incidents(self.sim.t)
        self.block_mode = False
        self._toast(f"{count} blocked aisle{'s' if count != 1 else ''} cleared", "good")

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_button.label = "Resume" if self.paused else "Pause"

    def _slower(self) -> None:
        self._set_tick_rate(self.tick_rate - (1 if self.tick_rate <= 6 else 2 if self.tick_rate <= 20 else 5))

    def _faster(self) -> None:
        self._set_tick_rate(self.tick_rate + (1 if self.tick_rate < 6 else 2 if self.tick_rate < 20 else 5))

    def _set_tick_rate(self, value: float) -> None:
        self.tick_rate = max(MIN_TICK_RATE, min(MAX_TICK_RATE, value))

    def _toggle(self, name: str) -> None:
        setattr(self, name, not getattr(self, name))
        if name == "show_labels":
            self._static_layer = None        # labels live in the cached floor

    def _quit(self) -> None:
        self.running = False

    def _select(self, robot_id: int) -> None:
        self.selected = robot_id % self.sim.n
        self.robot_dropdown.selected = str(self.selected)

    # ---------------------------------------------------------------- events
    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return
        # An open dropdown covers whatever is beneath it, so it sees the event first.
        dropdowns = sorted(self.tab_dropdowns[self.tab], key=lambda d: not d.open)
        was_open = any(d.open for d in dropdowns)
        for dropdown in dropdowns:
            if dropdown.handle_event(event, self.height):
                return
        if was_open and event.type == pygame.MOUSEBUTTONDOWN:
            return                           # the click only dismissed a list
        for button in list(self.tab_buttons.values()) + self.tab_widgets[self.tab] + self.buttons:
            if button.handle_event(event):
                return
        if event.type == pygame.MOUSEBUTTONDOWN:
            self._handle_click(event)
        elif event.type == pygame.KEYDOWN:
            self._handle_key(event)

    def _handle_click(self, event) -> None:
        position = event.pos
        if self.map_rect.collidepoint(position):
            shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
            if event.button == 1 and self.block_mode:
                self._block_at(position)
                self.block_mode = False
            elif event.button == 1:
                self._select_robot_at(position)
            elif event.button == 2 or (event.button == 3 and shift):
                self._order_at(self._nearest_node(position))
            elif event.button == 3:
                self._send_selected(self._nearest_node(position))
        elif event.button == 1 and self.dock_rect.collidepoint(position):
            for robot_id, rect in self._dock_hitboxes:
                if rect.collidepoint(position):
                    self._select(robot_id)
                    return
        elif event.button == 1 and self.tab == "ops":
            for order_id, rect in self._order_hitboxes:
                if rect.collidepoint(position):
                    self._assign_selected(order_id)
                    return

    def _handle_key(self, event) -> None:
        key = event.key
        back = bool(event.mod & pygame.KMOD_SHIFT)
        if key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
        elif key in (pygame.K_SPACE, pygame.K_p):
            self._toggle_pause()
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self._faster()
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._slower()
        elif key == pygame.K_r:
            self._toggle("show_routes")
        elif key == pygame.K_l:
            self._toggle("show_labels")
        elif key == pygame.K_t:
            self._toggle("show_traffic")
        elif key == pygame.K_o:
            self._toggle("show_orders")
        elif key == pygame.K_TAB:
            self._select(self.selected + (-1 if back else 1))
        elif key == pygame.K_c:
            self._cycle_controller(-1 if back else 1)
        elif key == pygame.K_m:
            self._on_protocol("race" if self.protocol == "auction" else "auction")
        elif key == pygame.K_f:
            self._fail_selected()
        elif key == pygame.K_g:
            self._charge_selected()
        elif key == pygame.K_u:
            self._order_at(self._nearest_node(pygame.mouse.get_pos()))
        elif key == pygame.K_b:
            self._block_at(pygame.mouse.get_pos())
        elif key == pygame.K_F1:
            self._set_tab("robot")
        elif key == pygame.K_F2:
            self._set_tab("ops")
        elif key == pygame.K_F5:
            self._restart()
        elif key in (pygame.K_RETURN, pygame.K_n):
            self._next_shift()
        elif pygame.K_1 <= key <= pygame.K_9 and key - pygame.K_1 < self.sim.n:
            self._select(key - pygame.K_1)

    def _nearest_node(self, position) -> int:
        points = np.array([self.node_screen(n) for n in range(self.floor.n_nodes)])
        return int(np.hypot(points[:, 0] - position[0], points[:, 1] - position[1]).argmin())

    def _select_robot_at(self, position) -> None:
        best, reach = None, max(18.0, self.scale * 0.9)
        for robot, world in zip(self.sim.robots, self.current):
            x, y = self.to_screen(*world)
            distance = math.hypot(x - position[0], y - position[1])
            if distance < reach:
                best, reach = robot.id, distance
        if best is not None:
            self._select(best)

    # ----------------------------------------------------------------- loop
    def run(self) -> None:
        try:
            while self.running:
                delta = self.clock.tick(60) / 1000.0
                for event in pygame.event.get():
                    self.handle_event(event)
                self._advance(delta)
                self._draw()
                pygame.display.flip()
        finally:
            pygame.quit()

    def tick(self) -> None:
        sim = self.sim
        if sim.done:
            return
        sim.step()
        self.previous = self.current
        self.current = [self._robot_world(r) for r in sim.robots]
        if sim.done:
            self.summary = sim.metrics()

    def _advance(self, delta: float) -> None:
        for toast in list(self.toasts):
            toast.update(delta)
            if toast.done:
                self.toasts.remove(toast)
        if self.paused or self.sim.done:
            self._tick_progress = 1.0
            return
        interval = 1.0 / self.tick_rate
        self._tick_accumulator += delta
        stepped = 0
        while self._tick_accumulator >= interval and stepped < 10:
            self.tick()
            self._tick_accumulator -= interval
            stepped += 1
        self._tick_accumulator = min(self._tick_accumulator, interval)
        self._tick_progress = min(1.0, self._tick_accumulator / interval)

    def screenshot(self, path: Path, ticks: int, tab: str | None = None) -> None:
        """Render one frame without a window (used for the README picture and for tests)."""
        for _ in range(ticks):
            self.tick()
        if tab:
            self._set_tab(tab)
        self._draw()
        pygame.image.save(self.screen, str(path))
        pygame.quit()

    # -------------------------------------------------------------- drawing
    def _draw(self) -> None:
        self.screen.fill(theme.BACKGROUND)
        self._draw_top_bar()
        self._draw_map()
        self._draw_dock()
        self._draw_sidebar()
        self._draw_bottom_bar()
        for dropdown in self.tab_dropdowns[self.tab]:
            dropdown.draw_overlay(self.screen, self.fonts)

    # ..................................................... static floor layer
    def _render_static_layer(self) -> pygame.Surface:
        """Floor, lanes, racks, pads and labels, drawn once and reused."""
        surface = pygame.Surface(self.map_rect.size, pygame.SRCALPHA)
        ox, oy = -self.map_rect.left, -self.map_rect.top
        floor, cfg, scale, fonts = self.floor, self.floor.config, self.scale, self.fonts
        width, height = floor.extent

        def at(x, y):
            px, py = self.to_screen(x, y)
            return px + ox, py + oy

        def box(x0, y0, x1, y1) -> pygame.Rect:
            (left, top), (right, bottom) = at(x0, y0), at(x1, y1)
            return pygame.Rect(int(left), int(top), int(right - left), int(bottom - top))

        outline = box(*self.world)
        theme.rounded_rect(surface, outline, theme.FLOOR, radius=8)
        # Zone bands: receiving at the top, fast-pick nearest the packing stations.
        fast_top = (min(cfg.fast_rows) - 0.5) * cfg.bay_pitch
        bands = ((self.world[1], 1.5 * cfg.bay_pitch, (24, 36, 42), "RECEIVING"),
                 (1.5 * cfg.bay_pitch, fast_top, theme.FLOOR, "BULK STORAGE"),
                 (fast_top, self.world[3], (30, 33, 46), "FAST PICK"))
        for top, bottom, colour, name in bands:
            band = box(self.world[0], top, self.world[2], bottom)
            pygame.draw.rect(surface, colour, band.clip(outline))
        if self.show_labels:
            mains = sorted(cfg.main_rows)
            for name, centre in (("BULK STORAGE", (mains[0] + mains[1]) / 2 * cfg.bay_pitch),
                                 ("FAST-PICK ZONE", (mains[-2] + mains[-1]) / 2 * cfg.bay_pitch)):
                label = pygame.transform.rotate(fonts.tiny.render(name, True, theme.TEXT_MUTED), 90)
                surface.blit(label, label.get_rect(center=(outline.left + 12, at(0, centre)[1])))
            label = fonts.tiny.render("RECEIVING", True, theme.TEXT_MUTED)
            surface.blit(label, label.get_rect(center=at(width / 2, -2.35)))
            label = fonts.tiny.render("PACKING AND DISPATCH", True, theme.TEXT_MUTED)
            surface.blit(label, label.get_rect(center=at(width / 2, height + 2.35)))

        # Lanes.
        lane_main, lane_aisle = max(6, int(scale * 1.5)), max(5, int(scale * 1.25))
        for eid in range(floor.n_edges):
            a, b = at(*floor.pos[floor.edge_u[eid]]), at(*floor.pos[floor.edge_v[eid]])
            pygame.draw.line(surface, LANE_MAIN if floor.main[eid] else LANE, a, b,
                             lane_main if floor.main[eid] else lane_aisle)
        for row in cfg.main_rows:                                     # dashed centre line on the main aisles
            y = at(0, row * cfg.bay_pitch)[1]
            x, end = at(0, 0)[0], at(width, 0)[0]
            while x < end:
                pygame.draw.line(surface, theme.AISLE_MARK, (x, y), (min(end, x + 9), y), 1)
                x += 18
        for node in range(floor.n_nodes):
            if floor.grid[node][0] in cfg.main_rows:
                pygame.draw.circle(surface, theme.AISLE_MARK, at(*floor.pos[node]), 2)

        # Racks, with a darker face below the top surface so they read as solid.
        depth = max(2, int(scale * 0.22))
        for x0, y0, x1, y1 in floor.racks:
            block = box(x0, y0, x1, y1)
            pygame.draw.rect(surface, theme.SHELF_FACE, block, border_radius=3)
            top_face = pygame.Rect(block.left, block.top, block.width, block.height - depth)
            pygame.draw.rect(surface, theme.SHELF_TOP, top_face, border_radius=3)
            pygame.draw.rect(surface, theme.SHELF_EDGE, top_face, width=1, border_radius=3)
            divider = theme.mix(theme.SHELF_TOP, theme.SHELF_FACE, 0.55)
            row = math.ceil(y0 / cfg.bay_pitch - 0.5)
            while (row + 0.5) * cfg.bay_pitch < y1:
                y = at(0, (row + 0.5) * cfg.bay_pitch)[1]
                pygame.draw.line(surface, divider, (top_face.left + 2, y), (top_face.right - 3, y), 1)
                row += 1
            pygame.draw.line(surface, divider, (top_face.centerx, top_face.top + 2), (top_face.centerx, top_face.bottom - 3), 1)

        # Stations, docks and charger bases.
        pad_w, pad_h = 3.1, 1.5
        for kind, nodes, colour, dim in (("PACK", floor.stations, theme.DISPATCH, theme.DISPATCH_DIM),
                                         ("DOCK", floor.docks, DOCK_COLOUR, DOCK_DIM)):
            for index, node in enumerate(nodes):
                cx, cy = self.pad_centre(node)
                rect = box(cx - pad_w / 2, cy - pad_h / 2, cx + pad_w / 2, cy + pad_h / 2)
                pygame.draw.line(surface, dim, at(*floor.pos[node]), rect.center, max(3, int(scale * 0.5)))
                pygame.draw.rect(surface, dim, rect, border_radius=5)
                pygame.draw.rect(surface, colour, rect, width=2, border_radius=5)
                name = f"{kind} {index + 1}" if kind == "PACK" else f"{kind} {AISLE_LETTERS[index]}"
                label = fonts.label.render(name if rect.width > 52 else name[-1], True, colour)
                surface.blit(label, label.get_rect(center=rect.center))

        if self.show_labels:
            for aisle in range(cfg.aisles):                           # aisle letters painted on the floor
                letter = fonts.tiny.render(AISLE_LETTERS[aisle % 26], True, theme.TEXT_SECONDARY)
                for row in cfg.main_rows:
                    surface.blit(letter, letter.get_rect(center=at(aisle * cfg.aisle_pitch + 0.62,
                                                                   row * cfg.bay_pitch - 0.42)))
            for row in range(cfg.bays):
                if row not in cfg.main_rows:
                    number = fonts.tiny.render(str(row), True, theme.TEXT_MUTED)
                    surface.blit(number, number.get_rect(center=at(width + 2.7, row * cfg.bay_pitch)))
        pygame.draw.rect(surface, theme.PANEL_BORDER_LIGHT, outline, width=1, border_radius=8)
        return surface

    # ....................................................... dynamic map layer
    def _draw_map(self) -> None:
        theme.panel(self.screen, self.map_rect, radius=12)
        if self._static_layer is None:
            self._static_layer = self._render_static_layer()
        self.screen.blit(self._static_layer, self.map_rect.topleft)
        self.screen.set_clip(self.map_rect)
        if self.show_traffic:
            self._draw_traffic()
        self._draw_blocks()
        self._draw_chargers()
        if self.show_orders:
            self._draw_orders()
        if self.show_routes:
            self._draw_routes()
        self._draw_goal_markers()
        self._draw_robots()
        self._draw_toasts()
        self._draw_map_legend()
        if self.block_mode:
            theme.text(self.screen, self.fonts.label, "CLICK AN AISLE TO BLOCK IT",
                       (self.map_rect.centerx, self.map_rect.top + 30), theme.OBSTACLE, align="center")
        if self.summary is not None:
            self._draw_summary()
        self.screen.set_clip(None)

    def _draw_traffic(self) -> None:
        if self._overlay is None or self._overlay.get_size() != self.screen.get_size():
            self._overlay = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        layer, floor, sim = self._overlay, self.floor, self.sim
        layer.fill((0, 0, 0, 0))
        mult, drawn = sim.traffic.mult, False
        for eid in range(floor.n_edges):
            if mult[eid] > 1.6:
                a, b = self.node_screen(int(floor.edge_u[eid])), self.node_screen(int(floor.edge_v[eid]))
                alpha = int(45 + 95 * min(1.0, (mult[eid] - 1.6) / 2.4))
                pygame.draw.line(layer, (*traffic_colour(mult[eid]), alpha), a, b,
                                 max(3, int(self.scale * (0.8 if floor.main[eid] else 0.6))))
                drawn = True
        if drawn:
            self.screen.blit(layer, (0, 0))

    def _draw_blocks(self) -> None:
        floor = self.floor
        for incident in self.sim.traffic.incidents:
            a, b = self.node_screen(int(floor.edge_u[incident.edge])), self.node_screen(int(floor.edge_v[incident.edge]))
            x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            size = max(8, int(self.scale * 0.55))
            points = [(x, y - size), (x - size, y + size * 0.75), (x + size, y + size * 0.75)]
            pygame.draw.polygon(self.screen, theme.OBSTACLE, points)
            pygame.draw.polygon(self.screen, theme.BACKGROUND, points, 2)
            mark = self.fonts.label.render("!", True, theme.TEXT)
            self.screen.blit(mark, mark.get_rect(center=(x, y + size * 0.15)))

    def _draw_bolt(self, rect: pygame.Rect, colour) -> None:
        cx, cy = rect.center
        unit = max(2.0, rect.height * 0.30)
        pygame.draw.polygon(self.screen, colour, [
            (cx + unit * 0.18, cy - unit), (cx - unit * 0.52, cy + unit * 0.12), (cx - unit * 0.05, cy + unit * 0.12),
            (cx - unit * 0.22, cy + unit), (cx + unit * 0.55, cy - unit * 0.18), (cx + unit * 0.06, cy - unit * 0.18)])

    def _draw_chargers(self) -> None:
        sim, floor = self.sim, self.floor
        pulse = 0.5 + 0.5 * abs((time.time() * 1.4) % 2.0 - 1.0)
        half = max(9, int(self.scale * 0.75))
        for index, node in enumerate(floor.chargers):
            centre = self.to_screen(*self.pad_centre(node))
            rect = pygame.Rect(0, 0, half * 2, half * 2)
            rect.center = (int(centre[0]), int(centre[1]))
            busy = len(sim.charging[node])
            waiting = sum(r.state == QUEUED and r.node == node for r in sim.robots)
            pygame.draw.line(self.screen, theme.STATION_DIM, self.node_screen(node), rect.center,
                             max(3, int(self.scale * 0.5)))
            pygame.draw.rect(self.screen, theme.mix(theme.STATION_DIM, theme.STATION, pulse if busy else 0.2), rect,
                             border_radius=5)
            pygame.draw.rect(self.screen, theme.STATION, rect, width=2, border_radius=5)
            self._draw_bolt(rect, (40, 30, 5) if busy else theme.STATION)
            if self.show_labels:
                text = f"CS{index + 1}  {busy}/{sim.cfg.charger_slots}" + (f" +{waiting}" if waiting else "")
                label = self.fonts.tiny.render(text, True, theme.STATION)
                self.screen.blit(label, label.get_rect(midtop=(rect.centerx, rect.bottom + 3)))

    def _draw_orders(self) -> None:
        sim, floor = self.sim, self.floor
        waiting: dict[int, list] = {}
        for package in sim.open:
            waiting.setdefault(package.pickup, []).append(package)
        blink = (pygame.time.get_ticks() // 300) % 2 == 0
        size = max(4, int(self.scale * 0.3))
        for node, packages in waiting.items():
            packages.sort(key=lambda p: -p.priority)
            if node in floor.docks:
                x, y = self.to_screen(*self.pad_centre(node))
                y -= self.scale * 1.15
            else:
                x, y = self.node_screen(node)
                x += self.scale * 0.95                 # against the rack face, out of the lane
            shown = packages[:3]
            for index, package in enumerate(shown):
                cy = y + (index - (len(shown) - 1) / 2) * (size * 2 + 2)
                colour = PRIORITY_COLOURS[package.priority]
                if sim.t > package.deadline and blink:
                    colour = theme.mix(colour, theme.BACKGROUND, 0.6)
                points = [(x, cy - size), (x + size, cy), (x, cy + size), (x - size, cy)]
                pygame.draw.polygon(self.screen, colour, points)
                pygame.draw.polygon(self.screen, theme.BACKGROUND, points, 1)
            if len(packages) > 3:
                extra = self.fonts.tiny.render(f"+{len(packages) - 3}", True, theme.TEXT_SECONDARY)
                self.screen.blit(extra, extra.get_rect(midleft=(x + size + 2, y)))

    def _route_points(self, robot) -> list[tuple[float, float]]:
        if robot.state in (FAILED, IDLE, QUEUED, CHARGING):
            return []
        start = robot.to if robot.edge >= 0 else robot.node
        if start == robot.target and robot.edge < 0:
            return []
        points = [self.to_screen(*self._interpolated(robot))]
        points += [self.node_screen(n) for n in self._path(start, robot.target)]
        return points

    def _draw_routes(self) -> None:
        if self._overlay is None or self._overlay.get_size() != self.screen.get_size():
            self._overlay = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        layer = self._overlay
        layer.fill((0, 0, 0, 0))
        for robot in self.sim.robots:
            points = self._route_points(robot)
            if len(points) < 2:
                continue
            colour = theme.robot_colour(robot.id)
            if robot.id == self.selected:
                pygame.draw.lines(layer, theme.with_alpha(colour, 70), False, points, max(5, int(self.scale * 0.5)))
                pygame.draw.lines(layer, theme.with_alpha(colour, 255), False, points, max(2, int(self.scale * 0.14)))
                if robot.state == TO_PICKUP and robot.target_pkg is not None:      # the delivery leg that follows
                    leg = [self.node_screen(n) for n in self._path(robot.target_pkg.pickup, robot.target_pkg.drop)]
                    if len(leg) > 1:
                        pygame.draw.lines(layer, theme.with_alpha(colour, 110), False, leg, 2)
            else:
                pygame.draw.lines(layer, theme.with_alpha(colour, 50), False, points, max(1, int(self.scale * 0.1)))
        self.screen.blit(layer, (0, 0))

    def _draw_goal_markers(self) -> None:
        sim = self.sim
        radius = max(4, int(self.scale * 0.3))
        for robot in sim.robots:
            if robot.state not in (TO_PICKUP, TO_DROPOFF, TO_CHARGER, TO_STATION):
                continue
            colour = theme.robot_colour(robot.id)
            x, y = self.node_screen(robot.target)
            centre = (int(x), int(y))
            pygame.draw.circle(self.screen, colour, centre, radius, 2)
            pygame.draw.circle(self.screen, colour, centre, max(2, radius // 3))
            if robot.id == self.selected:
                ring = radius + 4 + int(3 * abs((time.time() * 2) % 2 - 1))
                pygame.draw.circle(self.screen, colour, centre, ring, 1)
                flag = self.fonts.label.render(sim.place(robot.target), True, theme.TEXT_INVERSE)
                backing = flag.get_rect(midbottom=(x, y - radius - 5)).inflate(10, 6)
                pygame.draw.rect(self.screen, colour, backing, border_radius=4)
                self.screen.blit(flag, flag.get_rect(center=backing.center))

    def _interpolated(self, robot) -> np.ndarray:
        previous, current = self.previous[robot.id], self.current[robot.id]
        if np.hypot(*(current - previous)) > 4.0:          # towed to a station after a repair: do not glide
            return current
        return previous + (current - previous) * self._tick_progress

    def _draw_robots(self) -> None:
        sim = self.sim
        radius = max(6, int(self.scale * 0.42))
        now = pygame.time.get_ticks()
        for robot in sim.robots:
            world = self._interpolated(robot)
            x, y = self.to_screen(*world)
            point = (int(x), int(y))
            colour = theme.robot_colour(robot.id)
            selected = robot.id == self.selected
            if selected:
                halo = pygame.Surface((radius * 6, radius * 6), pygame.SRCALPHA)
                pygame.draw.circle(halo, theme.with_alpha(colour, 55), (radius * 3, radius * 3), radius * 2)
                self.screen.blit(halo, (point[0] - radius * 3, point[1] - radius * 3))
            body = pygame.Rect(0, 0, radius * 2, radius * 2)
            body.center = point
            if robot.state == FAILED:
                pygame.draw.rect(self.screen, (70, 76, 88), body, border_radius=max(2, radius // 2))
                cross = theme.ALERT if (now // 350) % 2 else (130, 50, 50)
                pygame.draw.line(self.screen, cross, body.inflate(-6, -6).topleft, body.inflate(-6, -6).bottomright, 3)
                pygame.draw.line(self.screen, cross, body.inflate(-6, -6).bottomleft, body.inflate(-6, -6).topright, 3)
            else:
                fill = colour if robot.state != IDLE else theme.mix(colour, theme.FLOOR, 0.45)
                pygame.draw.rect(self.screen, theme.mix(colour, (0, 0, 0), 0.45), body.move(0, 2), border_radius=radius // 2)
                pygame.draw.rect(self.screen, fill, body, border_radius=max(2, radius // 2))
                delta = self.current[robot.id] - self.previous[robot.id]
                length = float(np.hypot(*delta))
                if 1e-6 < length < 4.0:                    # a dot on the leading edge shows the direction of travel
                    tip = (point[0] + delta[0] / length * radius * 0.75, point[1] + delta[1] / length * radius * 0.75)
                    pygame.draw.circle(self.screen, theme.mix(colour, (255, 255, 255), 0.65),
                                       (int(tip[0]), int(tip[1])), max(1, radius // 3))
                if robot.state == CHARGING:
                    pygame.draw.circle(self.screen, theme.CHARGING, point, radius + 4, 2)
                elif robot.state in (QUEUED, TO_CHARGER):
                    pygame.draw.circle(self.screen, theme.WARN, point, radius + 3, 1)
                if self.show_labels and self.scale >= 11:
                    label = self.fonts.tiny.render(str(robot.id + 1), True, theme.TEXT_INVERSE)
                    self.screen.blit(label, label.get_rect(center=point))
                if robot.carrying is not None:             # the load, coloured by its priority
                    load = pygame.Rect(body.right - 4, body.top - 5, max(7, radius - 1), max(7, radius - 1))
                    pygame.draw.rect(self.screen, PRIORITY_COLOURS[robot.carrying.priority], load, border_radius=2)
                    pygame.draw.rect(self.screen, theme.BACKGROUND, load, width=1, border_radius=2)
                gauge = pygame.Rect(point[0] - radius, point[1] + radius + 3, radius * 2, 3)
                fraction = max(0.0, min(1.0, robot.battery / sim.cfg.battery_capacity))
                pygame.draw.rect(self.screen, theme.PANEL_BORDER, gauge, border_radius=2)
                pygame.draw.rect(self.screen, theme.CHARGING if robot.state == CHARGING else theme.battery_colour(fraction),
                                 pygame.Rect(gauge.left, gauge.top, int(gauge.width * fraction), gauge.height),
                                 border_radius=2)
            if selected:
                pygame.draw.rect(self.screen, theme.TEXT, body.inflate(6, 6), width=2, border_radius=max(3, radius // 2))

    def _draw_toasts(self) -> None:
        y = self.map_rect.bottom - 14
        for toast in reversed(self.toasts):
            colour = SEVERITY.get(toast.severity, theme.TEXT_SECONDARY)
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
        x, y = self.map_rect.left + 16, self.map_rect.top + 10
        for label, colour in (("Rack", theme.SHELF_TOP), ("Packing", theme.DISPATCH), ("Receiving dock", DOCK_COLOUR),
                              ("Charger", theme.STATION), ("Slow or blocked aisle", theme.OBSTACLE)):
            pygame.draw.rect(self.screen, colour, pygame.Rect(x, y + 3, 10, 10), border_radius=2)
            rendered = self.fonts.tiny.render(label, True, theme.TEXT_MUTED)
            self.screen.blit(rendered, (x + 16, y))
            x += 16 + rendered.get_width() + 16
        x = self.map_rect.right - 16
        for name, colour in reversed(list(zip(PRIORITY_NAMES, PRIORITY_COLOURS))):
            rendered = self.fonts.tiny.render(f"{name} order", True, theme.TEXT_MUTED)
            x -= rendered.get_width()
            self.screen.blit(rendered, (x, y))
            x -= 10
            pygame.draw.polygon(self.screen, colour, [(x, y + 3), (x + 5, y + 8), (x, y + 13), (x - 5, y + 8)])
            x -= 18

    def _draw_summary(self) -> None:
        s, fonts = self.summary, self.fonts
        w, h = 500, 318
        box = pygame.Rect(0, 0, w, h)
        box.center = self.map_rect.center
        shade = pygame.Surface(self.map_rect.size, pygame.SRCALPHA)
        shade.fill((6, 9, 14, 175))
        self.screen.blit(shade, self.map_rect.topleft)
        theme.rounded_rect(self.screen, box, theme.PANEL_RAISED, radius=14, border=2, border_colour=theme.ACCENT)
        theme.text(self.screen, fonts.title, f"Shift {self.shift} complete", (box.left + 26, box.top + 18))
        theme.text(self.screen, fonts.small, f"{self.options[self.option]['label']}  |  "
                   f"{'cooperative auction' if self.protocol == 'auction' else 'competitive race'}  |  "
                   f"{SCENARIO_LABELS[self.scenario].lower()}", (box.left + 28, box.top + 54), theme.ACCENT)
        rows = (("Fleet score", f"{s['fleet_score']:.1f}"), ("Delivered", f"{s['delivered']} of {s['created']}"),
                ("On time", f"{s['on_time_rate']:.0%}"), ("Urgent on time", f"{s['urgent_on_time_rate']:.0%}"),
                ("Energy per delivery", f"{s['energy_per_delivery']:.1f}"), ("Wasted trips", f"{s['wasted_trips']}"),
                ("Breakdowns / orders handed on", f"{s['failures']} / {s['redistributed']}"),
                ("Fairness (Jain index)", f"{s['fairness']:.2f}"))
        y = box.top + 88
        for caption, value in rows:
            theme.text(self.screen, fonts.body, caption, (box.left + 28, y), theme.TEXT_SECONDARY)
            theme.text(self.screen, fonts.subheading, value, (box.right - 28, y), theme.TEXT, align="right")
            y += 23
        theme.text(self.screen, fonts.label, "ENTER  next shift        F5  run it again        C  change controller",
                   (box.centerx, box.bottom - 30), theme.TEXT_MUTED, align="center")

    # ................................................................ top bar
    def _draw_top_bar(self) -> None:
        theme.panel(self.screen, self.top_rect, radius=12, raised=True)
        sim, m, fonts, top = self.sim, self.sim.m, self.fonts, self.top_rect
        theme.text(self.screen, fonts.title, "Warehouse Fleet Operations", (top.left + 20, top.top + 10))
        option = self.options[self.option]
        auction = self.protocol == "auction"
        rect = theme.text(self.screen, fonts.small, f"Shift {self.shift}   |   ", (top.left + 22, top.top + 45),
                          theme.TEXT_SECONDARY)
        rect = theme.text(self.screen, fonts.small, option["label"], (rect.right, rect.top),
                          theme.ACCENT if option["learned"] else theme.WARN)
        theme.text(self.screen, fonts.small, f"   |   {'cooperative auction' if auction else 'competitive race'}",
                   (rect.right, rect.top), theme.GOOD if auction else theme.ALERT)

        delivered = m["delivered"]
        on_time = m["on_time"] / delivered if delivered else 0.0
        live = [r for r in sim.robots if r.state != FAILED]
        battery = float(np.mean([r.battery for r in live])) / sim.cfg.battery_capacity if live else 0.0
        down = sum(r.state == FAILED for r in sim.robots)
        metrics = [
            ("FLEET SCORE", f"{sim.team_cum:.0f}", theme.ACCENT),
            ("DELIVERED", f"{delivered}/{len(sim.packages)}", theme.GOOD),
            ("ON TIME", f"{on_time:.0%}" if delivered else "-", theme.GOOD if on_time > 0.7 else theme.WARN),
            ("OPEN ORDERS", f"{len(sim.open)}", theme.WARN if len(sim.open) > 12 else theme.TEXT),
            ("AVG BATTERY", f"{battery:.0%}", theme.battery_colour(battery)),
            ("CHARGING", f"{sum(r.state == CHARGING for r in sim.robots)}", theme.CHARGING),
            ("DOWN", f"{down}", theme.ALERT if down else theme.TEXT_SECONDARY),
            ("WASTED TRIPS", f"{m['wasted_trips']}", theme.ALERT if m["wasted_trips"] else theme.TEXT_SECONDARY),
            ("HANDED ON", f"{m['redistributed']}", theme.WARN if m["redistributed"] else theme.TEXT_SECONDARY),
            ("TICK", f"{sim.t}/{sim.cfg.horizon}", theme.TEXT_SECONDARY),
        ]
        cell = 104
        room = top.width - 430
        while len(metrics) * cell > room and len(metrics) > 4:
            metrics.pop(-2)
        x = top.right - cell * len(metrics) - 10
        for caption, value, colour in metrics:
            theme.text(self.screen, fonts.tiny, caption, (x + cell // 2, top.top + 13), theme.TEXT_MUTED, align="center")
            theme.text(self.screen, fonts.heading, value, (x + cell // 2, top.top + 30), colour, align="center")
            x += cell
        # Shift clock along the bottom edge, with the pick waves marked.
        bar = pygame.Rect(top.right - cell * len(metrics) - 4, top.bottom - 12, cell * len(metrics) - 12, 4)
        pygame.draw.rect(self.screen, theme.PANEL_BORDER, bar, border_radius=2)
        traffic = sim.traffic.config
        for centre in traffic.rush_centres:
            half = traffic.rush_width * bar.width
            pygame.draw.rect(self.screen, theme.mix(theme.WARN, theme.PANEL, 0.55),
                             pygame.Rect(bar.left + centre * bar.width - half, bar.top, 2 * half, 4), border_radius=2)
        pygame.draw.rect(self.screen, theme.ACCENT,
                         pygame.Rect(bar.left, bar.top, int(bar.width * sim.t / sim.cfg.horizon), 4), border_radius=2)

    # ................................................................. dock
    def _task_text(self, robot) -> str:
        sim = self.sim
        if robot.state == FAILED:
            return f"back in {max(0, robot.repair_t - sim.t)}"
        if robot.state in (TO_PICKUP, TO_DROPOFF, TO_CHARGER, TO_STATION):
            return f"-> {sim.place(robot.target)}"
        return STATUS[robot.state][0].lower()

    def _draw_dock(self) -> None:
        theme.panel(self.screen, self.dock_rect, radius=12)
        fonts, sim = self.fonts, self.sim
        theme.text(self.screen, fonts.label, "FLEET", (self.dock_rect.left + 16, self.dock_rect.top + 9), theme.TEXT_MUTED)
        count = sim.n
        available = self.dock_rect.width - 32
        rows = 1 if count <= 12 else 2
        per_row = -(-count // rows)
        gap = 8
        chip_width = max(58, (available - gap * (per_row - 1)) // per_row)
        chip_height = 60 if rows == 1 else 31
        compact = rows > 1 or chip_width < 72
        self._dock_hitboxes = []
        for index, robot in enumerate(sim.robots):
            row, column = divmod(index, per_row)
            rect = pygame.Rect(self.dock_rect.left + 16 + column * (chip_width + gap),
                               self.dock_rect.top + 30 + row * (chip_height + 5), chip_width, chip_height)
            self._dock_hitboxes.append((robot.id, rect))
            selected = robot.id == self.selected
            colour = theme.robot_colour(robot.id)
            theme.rounded_rect(self.screen, rect, theme.PANEL_RAISED if selected else theme.PANEL, radius=8,
                               border=2 if selected else 1, border_colour=colour if selected else theme.PANEL_BORDER)
            pygame.draw.rect(self.screen, colour, pygame.Rect(rect.left, rect.top, 4, rect.height),
                             border_top_left_radius=8, border_bottom_left_radius=8)
            severity = STATUS[robot.state][1]
            fraction = max(0.0, min(1.0, robot.battery / sim.cfg.battery_capacity))
            theme.text(self.screen, fonts.small if compact else fonts.subheading, f"R{robot.id + 1}",
                       (rect.left + 11, rect.top + (3 if compact else 6)), theme.TEXT)
            if not compact:
                theme.text(self.screen, fonts.tiny, f"{robot.delivered}", (rect.right - 22, rect.top + 8),
                           theme.TEXT_SECONDARY, align="right")
            pygame.draw.circle(self.screen, SEVERITY.get(severity, theme.TEXT_MUTED),
                               (rect.right - 11, rect.top + (10 if compact else 14)), 4)
            gauge = pygame.Rect(rect.left + 11, rect.bottom - (10 if compact else 30), rect.width - 22,
                                5 if compact else 6)
            pygame.draw.rect(self.screen, theme.PANEL_BORDER, gauge, border_radius=3)
            pygame.draw.rect(self.screen, theme.CHARGING if robot.state == CHARGING else theme.battery_colour(fraction),
                             pygame.Rect(gauge.left, gauge.top, int(gauge.width * fraction), gauge.height), border_radius=3)
            if not compact:
                theme.text(self.screen, fonts.tiny, theme.truncate(fonts.tiny, self._task_text(robot), rect.width - 22),
                           (rect.left + 11, rect.bottom - 19), theme.TEXT_SECONDARY)

    # .............................................................. sidebar
    def _box(self, left: int, top: int, width: int, height: int, title: str) -> pygame.Rect:
        box = pygame.Rect(left, top, width, height)
        theme.rounded_rect(self.screen, box, theme.PANEL_RAISED, radius=10, border=1, border_colour=theme.PANEL_BORDER)
        theme.text(self.screen, self.fonts.label, title, (box.left + 14, box.top + 10), theme.TEXT_MUTED)
        return box

    def _draw_sidebar(self) -> None:
        theme.panel(self.screen, self.sidebar_rect, radius=12)
        left, width = self.sidebar_rect.left + 16, self.sidebar_rect.width - 32
        for name, button in self.tab_buttons.items():
            button.accent = theme.ACCENT if name == self.tab else theme.PANEL_BORDER
            button.text_colour = theme.TEXT if name == self.tab else theme.TEXT_SECONDARY
            button.draw(self.screen, self.fonts)
        if self.tab == "robot":
            self._draw_robot_tab(left, width)
        else:
            self._draw_ops_tab(left, width)

    def _draw_robot_tab(self, left: int, width: int) -> None:
        if not self.robot_dropdown.open:
            self.robot_dropdown.options = self._robot_options()
        self.robot_dropdown.selected = str(self.selected)
        self.robot_dropdown.draw(self.screen, self.fonts)
        y = self._draw_robot_card(left, self.robot_dropdown.rect.bottom + 10, width)

        box = self._box(left, y + 10, width, 150, "COMMAND THIS ROBOT")
        inner_left, inner_width = box.left + 14, width - 28
        row = box.top + 32
        for dropdown, button in ((self.destination_dropdown, self.send_button), (self.order_dropdown, self.assign_button)):
            dropdown.rect.update(inner_left, row, inner_width - 96, 32)
            button.rect.update(dropdown.rect.right + 8, row, 88, 32)
            row += 38
        if not self.order_dropdown.open:
            self.order_dropdown.set_options(self._order_options())
        half = (inner_width - 8) // 2
        self.charge_button.rect.update(inner_left, row, half, 30)
        self.fail_button.rect.update(inner_left + half + 8, row, inner_width - half - 8, 30)
        failed = self._robot().state == FAILED
        self.fail_button.label = "Repair now" if failed else "Break down"
        self.fail_button.accent = theme.GOOD if failed else theme.ALERT
        for widget in (self.destination_dropdown, self.order_dropdown, self.send_button, self.assign_button,
                       self.charge_button, self.fail_button):
            widget.draw(self.screen, self.fonts)
        self._draw_event_log(left, box.bottom + 10, width)

    def _draw_robot_card(self, left: int, top: int, width: int) -> int:
        sim, fonts, robot = self.sim, self.fonts, self._robot()
        colour = theme.robot_colour(robot.id)
        package = robot.carrying if robot.carrying is not None else robot.target_pkg
        if robot.state == FAILED:
            doing = f"{'flat battery' if robot.fail_cause == 'battery' else 'breakdown'}, back in {max(0, robot.repair_t - sim.t)}"
        elif package is not None:
            doing = f"{'delivering' if robot.carrying is not None else 'collecting'} P{package.id} ({package.kind})"
        else:
            doing = STATUS[robot.state][0].lower()
        if package is not None:
            slack = package.deadline - sim.t
            order = f"{PRIORITY_NAMES[package.priority]}, " + (f"due in {slack:.0f}" if slack >= 0 else f"{-slack:.0f} late")
        else:
            order = "-"
        where = sim.place(robot.node) if robot.edge < 0 else f"{sim.place(robot.frm)} > {sim.place(robot.to)}"
        moving = robot.state in (TO_PICKUP, TO_DROPOFF, TO_CHARGER, TO_STATION)
        rows = (
            ("Doing", doing), ("Order", order),
            ("Position", f"{where}   ->   {sim.place(robot.target)}" if moving else where),
            ("Deliveries", f"{robot.delivered}    (own score {robot.total:.1f})"),
            ("Distance travelled", f"{robot.distance:.0f} m"), ("Energy used", f"{robot.energy:.0f} units"),
            ("Yields / wasted trips", f"{robot.yields} / {robot.wasted}"), ("Breakdowns", f"{robot.failures}"),
            ("Utilisation", f"{robot.busy_ticks / max(1, sim.t):.0%} moving"),
        )
        card = pygame.Rect(left, top, width, 66 + 16 * len(rows))
        theme.rounded_rect(self.screen, card, theme.PANEL_RAISED, radius=10, border=1, border_colour=theme.PANEL_BORDER)
        pygame.draw.rect(self.screen, colour, pygame.Rect(card.left, card.top, 4, card.height),
                         border_top_left_radius=10, border_bottom_left_radius=10)
        theme.text(self.screen, fonts.heading, f"Robot {robot.id + 1}", (card.left + 16, card.top + 9))
        status_pill(self.screen, (card.left + 16, card.top + 34), *STATUS[robot.state], fonts)
        fraction = max(0.0, robot.battery / sim.cfg.battery_capacity)
        battery_bar(self.screen, pygame.Rect(card.right - 132, card.top + 11, 116, 22), fraction, fonts,
                    charging=robot.state == CHARGING)
        theme.text(self.screen, fonts.tiny, f"{max(0.0, robot.battery):.1f} / {sim.cfg.battery_capacity:.0f} units",
                   (card.right - 16, card.top + 37), theme.TEXT_MUTED, align="right")
        y = card.top + 60
        for caption, value in rows:
            theme.text(self.screen, fonts.small, caption, (card.left + 16, y), theme.TEXT_MUTED)
            late = "late" in value or robot.state == FAILED and caption == "Doing"
            theme.text(self.screen, fonts.small, theme.truncate(fonts.small, value, width - 158),
                       (card.right - 16, y), theme.ALERT if late else theme.TEXT, align="right")
            y += 16
        return card.bottom

    def _draw_event_log(self, left: int, top: int, width: int) -> None:
        height = self.sidebar_rect.bottom - top - 14
        if height < 56:
            return
        box = self._box(left, top, width, height, "ACTIVITY")
        rows = max(0, (height - 36) // 18)
        y = box.top + 32
        for tick, kind, message in reversed(self.sim.events[-rows:] if rows else []):
            colour = SEVERITY.get(EVENT_SEVERITY.get(kind, "info"), theme.TEXT_SECONDARY)
            pygame.draw.circle(self.screen, colour, (box.left + 18, y + 8), 3)
            theme.text(self.screen, self.fonts.small, f"{tick}", (box.left + 54, y), theme.TEXT_MUTED, align="right")
            theme.text(self.screen, self.fonts.small, theme.truncate(self.fonts.small, message, width - 84),
                       (box.left + 64, y), theme.TEXT_SECONDARY)
            y += 18

    def _draw_ops_tab(self, left: int, width: int) -> None:
        fonts = self.fonts
        box = self._box(left, self.content_top, width, 150, "SHIFT SETUP")
        inner_left, inner_width = box.left + 14, width - 28
        half = (inner_width - 8) // 2
        row = box.top + 32
        self.controller_dropdown.rect.update(inner_left, row, inner_width, 32)
        row += 38
        self.protocol_dropdown.rect.update(inner_left, row, half, 32)
        self.scenario_dropdown.rect.update(inner_left + half + 8, row, inner_width - half - 8, 32)
        row += 38
        third = (inner_width - 16) // 3
        self.robots_dropdown.rect.update(inner_left, row, third, 32)
        self.restart_button.rect.update(inner_left + third + 8, row, third, 32)
        self.next_button.rect.update(inner_left + 2 * third + 16, row, inner_width - 2 * third - 16, 32)

        box2 = self._box(left, box.bottom + 10, width, 112, "ORDERS AND DISRUPTIONS")
        row = box2.top + 32
        self.pickup_dropdown.rect.update(inner_left, row, inner_width - 188, 32)
        self.priority_dropdown.rect.update(self.pickup_dropdown.rect.right + 8, row, 112, 32)
        self.add_button.rect.update(self.priority_dropdown.rect.right + 8, row, 60, 32)
        row += 38
        self.surge_button.rect.update(inner_left, row, third, 30)
        self.block_button.rect.update(inner_left + third + 8, row, third, 30)
        self.clear_button.rect.update(inner_left + 2 * third + 16, row, inner_width - 2 * third - 16, 30)
        self.block_button.accent = theme.WARN if self.block_mode else theme.OBSTACLE
        for widget in self.tab_dropdowns["ops"] + self.tab_widgets["ops"]:
            widget.draw(self.screen, fonts)
        self._draw_order_queue(left, box2.bottom + 10, width)

    def _draw_order_queue(self, left: int, top: int, width: int) -> None:
        sim, fonts = self.sim, self.fonts
        self._order_hitboxes = []
        height = self.sidebar_rect.bottom - top - 14
        if height < 56:
            return
        box = self._box(left, top, width, height, f"OPEN ORDERS  ({len(sim.open)})")
        theme.text(self.screen, fonts.tiny, f"click one to give it to Robot {self.selected + 1}",
                   (box.right - 14, box.top + 11), theme.TEXT_MUTED, align="right")
        rows = max(0, (height - 38) // 19)
        orders = sorted(sim.open, key=lambda p: (-p.priority, p.deadline))
        mouse = pygame.mouse.get_pos()
        y = box.top + 32
        for package in orders[:rows]:
            rect = pygame.Rect(box.left + 6, y - 1, width - 12, 19)
            self._order_hitboxes.append((package.id, rect))
            if rect.collidepoint(mouse):
                theme.rounded_rect(self.screen, rect, theme.mix(theme.ACCENT, theme.PANEL, 0.78), radius=4)
            colour = PRIORITY_COLOURS[package.priority]
            cx, cy = box.left + 18, y + 8
            pygame.draw.polygon(self.screen, colour, [(cx, cy - 5), (cx + 5, cy), (cx, cy + 5), (cx - 5, cy)])
            theme.text(self.screen, fonts.small, f"P{package.id}", (box.left + 30, y), theme.TEXT_SECONDARY)
            theme.text(self.screen, fonts.small, f"{sim.place(package.pickup)} > {sim.place(package.drop)}",
                       (box.left + 76, y), theme.TEXT)
            theme.text(self.screen, fonts.small, package.kind, (box.left + 196, y), theme.TEXT_MUTED)
            slack = package.deadline - sim.t
            theme.text(self.screen, fonts.small, f"due {slack:.0f}" if slack >= 0 else f"late {-slack:.0f}",
                       (box.right - 58, y), theme.TEXT_SECONDARY if slack >= 0 else theme.ALERT, align="right")
            if package.claim is not None:
                theme.text(self.screen, fonts.small, f"R{package.claim + 1}", (box.right - 14, y),
                           theme.robot_colour(package.claim), align="right")
            elif package.chasers:
                theme.text(self.screen, fonts.small, f"x{package.chasers}", (box.right - 14, y), theme.ALERT, align="right")
            else:
                theme.text(self.screen, fonts.small, "-", (box.right - 14, y), theme.TEXT_MUTED, align="right")
            y += 19
        if not orders:
            theme.text(self.screen, fonts.small, "Nothing waiting.", (box.left + 14, y), theme.TEXT_MUTED)

    # ............................................................ bottom bar
    def _draw_bottom_bar(self) -> None:
        theme.panel(self.screen, self.bottom_rect, radius=12, raised=True)
        for button in self.buttons:
            button.draw(self.screen, self.fonts)
        theme.text(self.screen, self.fonts.small, f"{self.tick_rate:.0f} ticks/s",
                   (self.speed_centre, self.bottom_rect.top + 19), theme.TEXT_SECONDARY, align="center")
        for button, active in zip(self.buttons[3:7], (self.show_routes, self.show_labels, self.show_traffic,
                                                      self.show_orders)):
            if active:
                pygame.draw.circle(self.screen, theme.GOOD, (button.rect.right - 10, button.rect.top + 8), 3)
        hint = ("Click: select robot   |   Right-click: send it there   |   Middle-click or U: urgent order   |   "
                "B block aisle   C controller   M auction/race   F break   G charge   ENTER next shift")
        room = self.quit_button.rect.left - 16 - self.hint_left
        if room > 120:
            theme.text(self.screen, self.fonts.small, theme.truncate(self.fonts.small, hint, room),
                       (self.hint_left, self.bottom_rect.top + 19), theme.TEXT_MUTED)
