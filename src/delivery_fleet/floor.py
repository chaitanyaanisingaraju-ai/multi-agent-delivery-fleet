"""The warehouse floor: an aisle graph with racks, stations, docks and chargers.

The floor is a set of parallel picking aisles running between racks, joined by
wider cross-aisles ("main aisles") at the top, the middle and the bottom.

    row 0   ====D=======================D====   main aisle, receiving docks, chargers
            | | | | | | | | | | | | | |          picking aisles between racks
    row 4   =================================   main aisle, chargers
            | | | | | | | | | | | | | |          fast-pick zone (closest to packing)
    row 8   ==P=====P=====P=====P============   main aisle, packing stations

Robots can only change aisle on a main aisle, so a blocked or crowded aisle is
a real detour rather than a one-cell sidestep.

The map is built once with NetworkX (generation, connectivity, all-pairs
shortest paths) and then flattened into NumPy arrays and adjacency lists so the
simulator's inner loop never touches a graph object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math

import networkx as nx
import numpy as np

ZONE_BULK, ZONE_FAST, ZONE_RECEIVING = 0, 1, 2
ZONE_NAMES = ("bulk storage", "fast-pick", "receiving")
AISLE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class FloorConfig:
    aisles: int = 14                 # parallel picking aisles (columns of the graph)
    bays: int = 9                    # positions along an aisle, counting the main aisles
    aisle_pitch: float = 3.2         # distance between neighbouring aisles
    bay_pitch: float = 2.6           # distance between neighbouring bays
    main_rows: tuple[int, ...] = (0, 4, 8)          # rows that are cross-aisles
    stations: tuple[tuple[int, int], ...] = ((8, 2), (8, 5), (8, 8), (8, 11))   # packing stations (row, aisle)
    docks: tuple[tuple[int, int], ...] = ((0, 3), (0, 10))                       # receiving docks
    chargers: tuple[tuple[int, int], ...] = ((0, 0), (0, 13), (4, 0), (4, 13))
    fast_rows: tuple[int, ...] = (5, 6, 7)          # shelves nearest the packing stations
    fast_weight: float = 1.8                        # how much more often fast-pick shelves are ordered from
    main_speed: float = 1.4
    aisle_speed: float = 1.0
    main_capacity: int = 3
    aisle_capacity: int = 2


@dataclass(frozen=True)
class TrafficConfig:
    """Slow-downs from people and forklifts sharing the aisles."""

    update_every: int = 5
    rush_centres: tuple[float, ...] = (0.25, 0.70)   # pick waves, as fractions of the shift
    rush_width: float = 0.09
    zone_amplitude: tuple[float, float, float] = (0.5, 1.5, 0.9)   # bulk, fast-pick, receiving
    main_rush_factor: float = 1.45       # the main aisles carry most of the wave
    noise: float = 0.35
    incident_rate: float = 0.05          # chance of a new blockage per traffic update
    incident_severity: tuple[float, float] = (1.5, 3.5)
    incident_duration: tuple[int, int] = (40, 130)
    max_multiplier: float = 6.0
    intensity: float = 1.0               # global scale, raised for the "congested" stress test


class WarehouseFloor:
    """Static aisle network plus the lookup tables the simulator needs."""

    def __init__(self, config: FloorConfig | None = None) -> None:
        self.config = config or FloorConfig()
        cfg = self.config
        main_rows = set(cfg.main_rows)

        graph = nx.Graph()
        grid_to_node: dict[tuple[int, int], int] = {}
        for r in range(cfg.bays):
            for c in range(cfg.aisles):
                node = len(grid_to_node)
                grid_to_node[(r, c)] = node
                graph.add_node(node, grid=(r, c), pos=(c * cfg.aisle_pitch, r * cfg.bay_pitch))
        for (r, c), node in grid_to_node.items():
            if r + 1 < cfg.bays:                                   # along the picking aisle
                graph.add_edge(node, grid_to_node[(r + 1, c)], main=False)
            if c + 1 < cfg.aisles and r in main_rows:              # along a cross-aisle
                graph.add_edge(node, grid_to_node[(r, c + 1)], main=True)
        if not nx.is_connected(graph):
            raise ValueError("the floor is not connected: main_rows must include at least one row")

        self.graph = graph
        self.grid_to_node = grid_to_node
        self.n_nodes = graph.number_of_nodes()
        self.pos = np.array([graph.nodes[n]["pos"] for n in range(self.n_nodes)], dtype=np.float64)
        self.grid = [graph.nodes[n]["grid"] for n in range(self.n_nodes)]
        self.extent = ((cfg.aisles - 1) * cfg.aisle_pitch, (cfg.bays - 1) * cfg.bay_pitch)

        # ---- zones -------------------------------------------------------
        rows = np.array([g[0] for g in self.grid])
        zones = np.full(self.n_nodes, ZONE_BULK, dtype=np.int64)
        zones[rows <= 1] = ZONE_RECEIVING
        zones[rows >= min(cfg.fast_rows)] = ZONE_FAST
        self.zone = zones

        # ---- edges -------------------------------------------------------
        edges = list(graph.edges(data=True))
        self.n_edges = len(edges)
        self.edge_u = np.array([e[0] for e in edges], dtype=np.int64)
        self.edge_v = np.array([e[1] for e in edges], dtype=np.int64)
        self.main = np.array([e[2]["main"] for e in edges], dtype=bool)
        self.length = np.hypot(*(self.pos[self.edge_u] - self.pos[self.edge_v]).T)
        self.free_speed = np.where(self.main, cfg.main_speed, cfg.aisle_speed)
        self.capacity = np.where(self.main, cfg.main_capacity, cfg.aisle_capacity).astype(np.int64)
        self.free_time = self.length / self.free_speed
        self.edge_zone = np.maximum(zones[self.edge_u], zones[self.edge_v])
        for i, (u, v, data) in enumerate(edges):
            data["eid"] = i
            data["length"] = float(self.length[i])
            data["time"] = float(self.free_time[i])

        # adjacency: node -> [(neighbour, edge id, direction)]
        self.nbrs: list[list[tuple[int, int, int]]] = [[] for _ in range(self.n_nodes)]
        for i in range(self.n_edges):
            u, v = int(self.edge_u[i]), int(self.edge_v[i])
            self.nbrs[u].append((v, i, 0))
            self.nbrs[v].append((u, i, 1))

        # ---- all-pairs tables ---------------------------------------------
        self.tt = self._all_pairs("time")        # free-flow travel time
        self.dist = self._all_pairs("length")    # shortest aisle distance
        self.diameter = float(self.tt.max())

        # ---- special places -----------------------------------------------
        self.stations = [grid_to_node[rc] for rc in cfg.stations]
        self.docks = [grid_to_node[rc] for rc in cfg.docks]
        self.chargers = [grid_to_node[rc] for rc in cfg.chargers]
        # A shelf is any bay inside a picking aisle (not on a cross-aisle).
        self.shelves = [n for n in range(self.n_nodes) if self.grid[n][0] not in main_rows]
        weight = np.array([cfg.fast_weight if self.grid[n][0] in cfg.fast_rows else 1.0 for n in self.shelves])
        self.shelf_weight = weight / weight.sum()
        self.is_station = np.zeros(self.n_nodes, dtype=bool)
        self.is_station[self.stations] = True
        self.to_charger = self.tt[:, self.chargers].min(axis=1)
        self.dist_to_charger = self.dist[:, self.chargers].min(axis=1)
        self.nearest_station = np.array(self.stations)[self.tt[:, self.stations].argmin(axis=1)]
        self.racks = self._racks()

    # ------------------------------------------------------------------
    def _all_pairs(self, weight: str) -> np.ndarray:
        table = np.full((self.n_nodes, self.n_nodes), np.inf)
        for source, lengths in nx.all_pairs_dijkstra_path_length(self.graph, weight=weight):
            for target, value in lengths.items():
                table[source, target] = value
        return table

    def _racks(self) -> list[tuple[float, float, float, float]]:
        """Rack footprints (x0, y0, x1, y1) between aisles, for drawing only."""
        cfg = self.config
        half_aisle = min(0.8, cfg.aisle_pitch * 0.26)
        mains = sorted(cfg.main_rows)
        spans = [(a, b) for a, b in zip(mains, mains[1:]) if b - a > 1]
        racks = []
        for c in range(-1, cfg.aisles):                       # one rack against each side wall too
            x0, x1 = c * cfg.aisle_pitch + half_aisle, (c + 1) * cfg.aisle_pitch - half_aisle
            if c == -1:
                x0 = x1 - (cfg.aisle_pitch - 2 * half_aisle) * 0.5
            if c == cfg.aisles - 1:
                x1 = x0 + (cfg.aisle_pitch - 2 * half_aisle) * 0.5
            for a, b in spans:
                racks.append((x0, (a + 1) * cfg.bay_pitch - 0.45 * cfg.bay_pitch,
                              x1, (b - 1) * cfg.bay_pitch + 0.45 * cfg.bay_pitch))
        return racks

    def sample_order(self, rng, outbound_fraction: float) -> tuple[int, int]:
        """(pickup, drop): a pick from a shelf to packing, or a put-away from a dock to a shelf."""
        if rng.random() < outbound_fraction or not self.docks:
            pickup = int(rng.choice(self.shelves, p=self.shelf_weight))
            drop = int(rng.choice(self.stations))
        else:
            pickup = int(rng.choice(self.docks))
            drop = int(rng.choice(self.shelves))
        return pickup, drop

    def place(self, node: int) -> str:
        if node in self.stations:
            return f"Pack {self.stations.index(node) + 1}"
        if node in self.docks:
            return f"Dock {AISLE_LETTERS[self.docks.index(node)]}"
        if node in self.chargers:
            return f"Charger {self.chargers.index(node) + 1}"
        r, c = self.grid[node]
        return f"{AISLE_LETTERS[c % 26]}{r}"

    def live_times_to(self, target: int, edge_time: np.ndarray) -> np.ndarray:
        """Dijkstra from ``target`` over the current per-edge travel times."""
        best = np.full(self.n_nodes, np.inf)
        best[target] = 0.0
        heap = [(0.0, target)]
        while heap:
            d, n = heapq.heappop(heap)
            if d > best[n]:
                continue
            for m, eid, _ in self.nbrs[n]:
                nd = d + edge_time[eid]
                if nd < best[m]:
                    best[m] = nd
                    heapq.heappush(heap, (nd, m))
        return best

    def shortest_path(self, source: int, target: int) -> list[int]:
        return nx.shortest_path(self.graph, source, target, weight="time")


@dataclass
class Incident:
    edge: int
    severity: float
    until: int


@dataclass
class Traffic:
    """Time-varying travel-time multiplier per aisle segment (1.0 = clear)."""

    floor: WarehouseFloor
    config: TrafficConfig
    horizon: int
    rng: np.random.Generator
    mult: np.ndarray = field(init=False)
    incidents: list[Incident] = field(default_factory=list)
    version: int = 0

    def __post_init__(self) -> None:
        self._noise = np.zeros(self.floor.n_edges)
        self._class = np.where(self.floor.main, self.config.main_rush_factor, 1.0)
        self._amp = np.asarray(self.config.zone_amplitude)[self.floor.edge_zone] * self._class
        # Receiving peaks slightly later than the pick waves.
        self._shift = np.where(self.floor.edge_zone == ZONE_RECEIVING, 0.06, 0.0)
        self.mult = np.ones(self.floor.n_edges)
        self.update(0)

    def rush_level(self, t: int) -> float:
        frac = t / max(1, self.horizon)
        return float(sum(math.exp(-0.5 * ((frac - c) / self.config.rush_width) ** 2) for c in self.config.rush_centres))

    def update(self, t: int) -> None:
        cfg = self.config
        frac = t / max(1, self.horizon)
        wave = np.zeros(self.floor.n_edges)
        for centre in cfg.rush_centres:
            wave += np.exp(-0.5 * ((frac - centre - self._shift) / cfg.rush_width) ** 2)
        self._noise = 0.85 * self._noise + 0.15 * self.rng.normal(0.0, cfg.noise * 2.0, self.floor.n_edges)
        mult = 1.0 + cfg.intensity * (self._amp * wave + np.maximum(self._noise, 0.0))
        self.incidents = [i for i in self.incidents if i.until > t]
        if self.rng.random() < cfg.incident_rate * cfg.intensity:
            self.add_incident(int(self.rng.integers(self.floor.n_edges)), t)
        for incident in self.incidents:
            mult[incident.edge] += incident.severity
        self.mult = np.clip(mult, 1.0, cfg.max_multiplier)
        self.version += 1

    def add_incident(self, edge: int, t: int, severity: float | None = None, duration: int | None = None) -> Incident:
        cfg = self.config
        incident = Incident(
            edge=edge,
            severity=float(self.rng.uniform(*cfg.incident_severity)) if severity is None else severity,
            until=t + (int(self.rng.integers(*cfg.incident_duration)) if duration is None else duration),
        )
        self.incidents.append(incident)
        self.mult[edge] = min(cfg.max_multiplier, self.mult[edge] + incident.severity)
        self.version += 1
        return incident

    def clear_incidents(self, t: int) -> int:
        count = len(self.incidents)
        self.incidents = []
        self.update(t)
        return count
