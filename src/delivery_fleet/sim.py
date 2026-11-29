"""Fleet simulator: robots, orders, aisle congestion, batteries, failures, negotiation.

Every robot makes two kinds of decision, both by *scoring options*:

* a **task decision** whenever it is idle -- which open package to take, or
  whether to recharge or wait;
* a **route decision** at every aisle junction -- which aisle to take next.

A controller only ever supplies scores.  How scores become assignments is the
allocation *protocol*:

``auction``  cooperative.  Idle robots bid their scores; each package goes to
             the highest bidder, losers re-bid on what is left, and a claimed
             package is off the table for everybody else.
``race``     competitive.  No claims.  Each robot heads for whatever it scores
             highest; if two chase the same package the first to arrive gets
             it and the other has wasted the trip.

Everything exogenous -- orders, priority escalations, breakdowns, congestion --
is generated up front from the episode seed, so two controllers evaluated on
the same seed face exactly the same shift.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .floor import WarehouseFloor, Traffic, TrafficConfig

# ---- option / feature layout -------------------------------------------------
FEATURES = 20          # width of every option feature vector
ROUTE_FEATURES = 13    # the route head reads only the first 13
TIME_NORM = 40.0
HEAD_TASK, HEAD_ROUTE = 0, 1
MAX_ROUTE_OPTIONS = 4

IDLE, TO_PICKUP, TO_DROPOFF, TO_CHARGER, TO_STATION, QUEUED, CHARGING, FAILED = range(8)
STATE_NAMES = ("idle", "to pickup", "delivering", "to charger", "repositioning", "queued", "charging", "down")
OPEN, CARRIED, DELIVERED = range(3)
PRIORITY_NAMES = ("standard", "express", "urgent")


@dataclass(frozen=True)
class SimConfig:
    n_robots: int = 8
    horizon: int = 600
    protocol: str = "auction"            # "auction" (cooperative) or "race" (competitive)
    team_weight: float = 1.0             # share of the team reward in each robot's learning signal
    k_tasks: int = 6                     # candidate packages a robot considers at once
    gamma: float = 0.99

    # demand
    arrival_rate: float = 0.10           # orders per tick
    surge_count: int = 2
    surge_length: int = 30
    surge_factor: float = 2.5
    outbound_fraction: float = 0.7       # picks (shelf -> packing); the rest are put-aways (dock -> shelf)
    priority_probs: tuple[float, float, float] = (0.6, 0.3, 0.1)
    priority_value: tuple[float, float, float] = (1.0, 2.0, 4.0)
    deadline_base: tuple[float, float, float] = (60.0, 35.0, 20.0)
    deadline_factor: tuple[float, float, float] = (4.0, 3.0, 2.2)
    escalation_rate: float = 0.0015      # per open package per tick
    late_floor: float = 0.25
    late_window: float = 60.0
    undelivered_penalty: float = 0.5

    # energy
    battery_capacity: float = 100.0
    e_dist: float = 0.22
    e_tick: float = 0.04
    e_idle: float = 0.005
    carry_factor: float = 1.25
    charge_rate: float = 4.0
    charge_target: float = 0.95
    charger_slots: int = 2
    energy_cost: float = 0.01            # reward cost per battery unit
    strand_penalty: float = 4.0

    # reliability
    failure_rate: float = 0.0006         # per robot per tick
    repair_time: int = 70
    strand_recovery: int = 100

    # movement
    lane_gap: float = 0.5
    congestion_kappa: float = 0.7
    dwell: int = 2
    wait_ticks: int = 5
    manual_hold: int = 25                # ticks a robot stays put after an operator sends it somewhere

    @property
    def k_options(self) -> int:
        return self.k_tasks + 2


class Package:
    __slots__ = ("id", "pickup", "drop", "priority", "created", "deadline", "status", "claim",
                 "chasers", "carrier", "escalate_at", "redistributed", "delivered_at", "origin", "kind")

    def __init__(self, pid, pickup, drop, priority, created, deadline, escalate_at):
        self.id, self.pickup, self.drop, self.priority = pid, pickup, drop, priority
        self.created, self.deadline, self.escalate_at = created, deadline, escalate_at
        self.status, self.claim, self.chasers, self.carrier = OPEN, None, 0, None
        self.redistributed, self.delivered_at, self.origin = 0, None, pickup
        self.kind = "pick"


class Robot:
    __slots__ = ("id", "node", "prev", "edge", "dir", "frm", "to", "prog", "state", "battery", "target",
                 "target_pkg", "carrying", "dwell", "idle_until", "queue_t", "repair_t", "hops", "hop_budget",
                 "last", "acc", "mark", "last_t", "total", "delivered", "energy", "distance", "wasted",
                 "failures", "yields", "busy_ticks", "fail_cause", "manual")

    def __init__(self, rid, node, battery):
        self.id, self.node, self.prev, self.battery = rid, node, -1, battery
        self.edge, self.dir, self.frm, self.to, self.prog = -1, 0, node, node, 0.0
        self.state, self.target, self.target_pkg, self.carrying = IDLE, node, None, None
        self.dwell, self.idle_until, self.queue_t, self.repair_t = 0, 0, 0, 0
        self.hops, self.hop_budget = 0, 99
        self.last, self.acc, self.mark, self.last_t = None, 0.0, 0.0, 0
        self.total, self.delivered, self.energy, self.distance = 0.0, 0, 0.0, 0.0
        self.wasted, self.failures, self.yields, self.busy_ticks, self.fail_cause = 0, 0, 0, 0, ""
        self.manual = False

    @property
    def at_node(self) -> bool:
        return self.edge < 0


class FleetSim:
    def __init__(self, floor: WarehouseFloor, config: SimConfig, controllers, seed: int = 0, record: bool = False,
                 traffic_config: TrafficConfig | None = None, log_events: bool = False) -> None:
        self.floor, self.cfg, self.seed = floor, config, seed
        self.controllers = list(controllers)
        self.n = config.n_robots
        self.record, self.log_events = record, log_events
        self.K = config.k_options
        rng = np.random.default_rng([seed, 7919])
        self.traffic = Traffic(floor, traffic_config or TrafficConfig(), config.horizon,
                               np.random.default_rng([seed, 104729]))
        self.t = 0
        self.robots = [
            Robot(i, floor.stations[i % len(floor.stations)], float(rng.uniform(0.6, 1.0) * config.battery_capacity))
            for i in range(self.n)
        ]
        self.lanes: dict[tuple[int, int], list[Robot]] = {}
        self.charging: dict[int, list[Robot]] = {c: [] for c in floor.chargers}
        self.packages: list[Package] = []
        self.open: list[Package] = []
        self._schedule = self._generate_orders(rng)
        self._next_order = 0
        self._failures = self._generate_failures(rng)
        self._next_failure = 0
        self.team_cum = 0.0
        self.transitions: list[tuple] = []
        self.events: list[tuple[int, str, str]] = []
        self.done = False
        self._live_cache: dict[int, tuple[int, np.ndarray]] = {}
        self.m = dict(delivered=0, on_time=0, urgent=0, urgent_on_time=0, delivery_time=0.0, lateness=0.0,
                      value=0.0, redistributed=0, redistributed_delivered=0, failures=0, stranded=0,
                      wasted_trips=0, yields=0, delay=0.0, conflicts=0, auctions=0, escalations=0,
                      charges=0, queue_wait=0, moving_ticks=0)

    # ------------------------------------------------------------------ setup
    def _generate_orders(self, rng) -> list[tuple]:
        cfg, floor = self.cfg, self.floor
        last = int(cfg.horizon * 0.93)
        rate = np.full(last, cfg.arrival_rate)
        for _ in range(cfg.surge_count):
            start = int(rng.integers(20, max(21, last - cfg.surge_length)))
            rate[start:start + cfg.surge_length] *= cfg.surge_factor
        counts = rng.poisson(rate)
        counts[0] += max(2, self.n // 2)          # a few orders are already waiting at opening time
        orders = []
        for t in range(last):
            for _ in range(int(counts[t])):
                pickup, drop = floor.sample_order(rng, cfg.outbound_fraction)
                priority = int(rng.choice(3, p=cfg.priority_probs))
                escalate = t + int(rng.exponential(1.0 / cfg.escalation_rate)) if cfg.escalation_rate > 0 else 10 ** 9
                orders.append((t, pickup, drop, priority, escalate))
        return orders

    def _generate_failures(self, rng) -> list[tuple[int, int]]:
        cfg = self.cfg
        hits = rng.random((cfg.horizon, self.n)) < cfg.failure_rate
        return [(int(t), int(r)) for t, r in zip(*np.nonzero(hits)) if t > 5]

    def _deadline(self, t, pickup, drop, priority) -> float:
        cfg = self.cfg
        return t + cfg.deadline_base[priority] + cfg.deadline_factor[priority] * self.floor.tt[pickup, drop]

    def _event(self, kind: str, text: str) -> None:
        if self.log_events:
            self.events.append((self.t, kind, text))
            if len(self.events) > 400:
                del self.events[:200]

    def _reward(self, r: Robot, value: float) -> None:
        r.acc += value
        r.total += value
        self.team_cum += value

    # ------------------------------------------------------------- main loop
    def step(self) -> None:
        self.advance()
        pending = self.pending()
        if pending:
            scores = [self.controllers[p[0].id].task_scores(p[1], p[2], self, p[0]) for p in pending]
            self.resolve(pending, scores)

    def advance(self) -> None:
        """Everything in a tick except the task decisions."""
        cfg = self.cfg
        self.t += 1
        t = self.t
        if t % self.traffic.config.update_every == 0:
            self.traffic.update(t)
        # new orders
        sched = self._schedule
        while self._next_order < len(sched) and sched[self._next_order][0] <= t:
            _, pickup, drop, priority, escalate = sched[self._next_order]
            self._next_order += 1
            pkg = Package(len(self.packages), pickup, drop, priority, t, self._deadline(t, pickup, drop, priority), escalate)
            pkg.kind = "put-away" if pickup in self.floor.docks else "pick"
            self.packages.append(pkg)
            self.open.append(pkg)
            if priority == 2:
                self._event("urgent", f"Urgent order P{pkg.id} at {self.place(pickup)}")
        # priority escalations
        for pkg in self.open:
            if pkg.escalate_at <= t and pkg.priority < 2:
                self.escalate(pkg)
        # breakdowns
        fails = self._failures
        while self._next_failure < len(fails) and fails[self._next_failure][0] <= t:
            robot = self.robots[fails[self._next_failure][1]]
            self._next_failure += 1
            if robot.state != FAILED:
                self.fail(robot, "breakdown")
        self._move()
        self._service()
        if t >= cfg.horizon:
            self.finish()

    def escalate(self, pkg: Package) -> None:
        pkg.priority += 1
        pkg.escalate_at = 10 ** 9
        pkg.deadline = min(pkg.deadline, self._deadline(self.t, pkg.pickup, pkg.drop, pkg.priority))
        self.m["escalations"] += 1
        self._event("escalate", f"P{pkg.id} escalated to {PRIORITY_NAMES[pkg.priority]}")

    def add_package(self, pickup: int, drop: int, priority: int = 2) -> Package:
        """Operator-injected order (used by the live console)."""
        pkg = Package(len(self.packages), pickup, drop, priority, self.t,
                      self._deadline(self.t, pickup, drop, priority), 10 ** 9)
        pkg.kind = "put-away" if pickup in self.floor.docks else "pick"
        self.packages.append(pkg)
        self.open.append(pkg)
        self._event("urgent" if priority == 2 else "order", f"Operator order P{pkg.id} at {self.place(pickup)}")
        return pkg

    # ---------------------------------------------------------------- motion
    def lane_speed(self, eid: int, occupancy: int) -> float:
        floor = self.floor
        crowd = 1.0 + self.cfg.congestion_kappa * max(0, occupancy - 1) / floor.capacity[eid]
        return floor.free_speed[eid] / (self.traffic.mult[eid] * crowd)

    def edge_time(self, eid: int, direction: int) -> float:
        """Expected time to traverse an aisle segment if entered right now."""
        lane = self.lanes.get((eid, direction))
        return self.floor.length[eid] / self.lane_speed(eid, (len(lane) if lane else 0) + 1)

    def _move(self) -> None:
        cfg, floor = self.cfg, self.floor
        arrivals: dict[int, list[Robot]] = {}
        m = self.m
        for (eid, _), lane in self.lanes.items():
            if not lane:
                continue
            if len(lane) > 1:
                lane.sort(key=lambda r: -r.prog)
            length = floor.length[eid]
            speed = self.lane_speed(eid, len(lane))
            lost = 1.0 - speed / floor.free_speed[eid]
            lead = None
            for r in lane:
                p = r.prog + speed
                if lead is not None and p > lead - cfg.lane_gap:      # keep a safe following distance
                    p = max(r.prog, lead - cfg.lane_gap)
                    r.yields += 1
                    m["yields"] += 1
                if p >= length:
                    p = length
                    arrivals.setdefault(r.to, []).append(r)
                moved = p - r.prog
                spent = cfg.e_dist * moved * (cfg.carry_factor if r.carrying is not None else 1.0) + cfg.e_tick
                r.battery -= spent
                r.energy += spent
                r.distance += moved
                r.busy_ticks += 1
                self._reward(r, -cfg.energy_cost * spent)
                m["delay"] += lost
                m["moving_ticks"] += 1
                r.prog = p
                lead = p
        dead = [r for lane in self.lanes.values() for r in lane if r.battery <= 0.0]
        for r in dead:
            self.fail(r, "battery")
        for node, group in arrivals.items():
            group = [r for r in group if r.state != FAILED]
            if not group:
                continue
            if len(group) > 1:
                # One robot crosses a junction per tick; urgent cargo goes first.
                group.sort(key=lambda r: (-(r.carrying.priority if r.carrying is not None else -1), -r.yields, r.id))
                for r in group[1:]:
                    r.prog = floor.length[r.edge] - 0.01
                    r.yields += 1
                    m["yields"] += 1
            r = group[0]
            self.lanes[(r.edge, r.dir)].remove(r)
            r.prev, r.node, r.edge = r.frm, node, -1
            r.hops += 1
            if r.state == TO_PICKUP and r.target_pkg.status != OPEN:
                self._lost_race(r)
            else:
                self._depart(r)

    def _lost_race(self, r: Robot) -> None:
        r.wasted += 1
        self.m["wasted_trips"] += 1
        self._event("waste", f"R{r.id + 1} lost the race for P{r.target_pkg.id}")
        r.target_pkg.chasers -= 1
        r.target_pkg, r.state = None, IDLE

    def _depart(self, r: Robot) -> None:
        """Robot is at a node with somewhere to go: pick the next aisle segment."""
        n, target = r.node, r.target
        if n == target:
            self._at_target(r)
            return
        floor = self.floor
        base = floor.tt[n, target]
        slack = max(3.0, 0.3 * base)
        cands = []
        for nb, eid, direction in floor.nbrs[n]:
            detour = floor.free_time[eid] + floor.tt[nb, target] - base
            if detour > slack or (nb == r.prev and detour > 1e-6):
                continue
            cands.append((detour, nb, eid, direction))
        cands.sort()
        if r.hops > r.hop_budget:
            cands = cands[:1]
        cands = cands[:MAX_ROUTE_OPTIONS]
        choice = 0
        if len(cands) > 1:
            feats, mask = self._route_features(r, cands, base)
            scores = self.controllers[r.id].route_scores(feats, len(cands), self, r, cands)
            choice = int(np.argmax(scores[:len(cands)]))
            self._record(r, HEAD_ROUTE, feats, mask, choice)
        _, nb, eid, direction = cands[choice]
        r.edge, r.dir, r.frm, r.to, r.prog = eid, direction, n, nb, 0.0
        self.lanes.setdefault((eid, direction), []).append(r)

    def _route_features(self, r: Robot, cands, base: float):
        floor, cfg = self.floor, self.cfg
        feats = np.zeros((self.K, FEATURES), dtype=np.float32)
        mask = np.zeros(self.K, dtype=bool)
        pkg = r.carrying if r.carrying is not None else r.target_pkg
        urgency = pkg.priority / 2.0 if pkg is not None else 0.0
        tight = float(np.clip((pkg.deadline - self.t - base) / TIME_NORM, -1.0, 1.0)) if pkg is not None else 1.0
        mult, target = self.traffic.mult, r.target
        # Floor-wide congestion estimate: time to the target through each option, as the
        # warehouse system sees it right now.  The dispatcher baseline routes on the same number.
        live = self.live_times_to(target)
        through = [self.edge_time(eid, direction) + live[nb] for _, nb, eid, direction in cands]
        quickest = min(through)
        for i, (detour, nb, eid, direction) in enumerate(cands):
            lane = self.lanes.get((eid, direction))
            occ = len(lane) if lane else 0
            # Look one segment further: the best continuation from the far end.
            down_mult, down_occ, best = 1.0, 0.0, math.inf
            for nb2, eid2, dir2 in floor.nbrs[nb]:
                if nb2 == r.node:
                    continue
                cost = floor.free_time[eid2] + floor.tt[nb2, target]
                if cost < best:
                    lane2 = self.lanes.get((eid2, dir2))
                    best, down_mult = cost, mult[eid2]
                    down_occ = (len(lane2) if lane2 else 0) / floor.capacity[eid2]
            row = feats[i]
            row[0] = detour / 8.0
            row[1] = (mult[eid] - 1.0) / 3.0
            row[2] = occ / floor.capacity[eid]
            row[3] = floor.length[eid] / self.lane_speed(eid, occ + 1) / 8.0
            row[4] = (down_mult - 1.0) / 3.0
            row[5] = down_occ
            row[6] = base / TIME_NORM
            row[7] = urgency
            row[8] = r.battery / cfg.battery_capacity
            row[9] = 1.0 if floor.main[eid] else 0.0
            row[10] = 1.0 if i == 0 else 0.0
            row[11] = tight
            row[12] = (through[i] - quickest) / 8.0
            mask[i] = True
        return feats, mask

    def live_times_to(self, target: int) -> np.ndarray:
        """Traffic-aware travel time from every node to ``target`` (cached per traffic update)."""
        cached = self._live_cache.get(target)
        if cached is not None and cached[0] == self.traffic.version:
            return cached[1]
        times = self.floor.live_times_to(target, self.floor.free_time * self.traffic.mult)
        self._live_cache[target] = (self.traffic.version, times)
        return times

    # ------------------------------------------------------------ arrivals
    def _at_target(self, r: Robot) -> None:
        cfg = self.cfg
        if r.state == TO_PICKUP:
            pkg = r.target_pkg
            if pkg.status != OPEN:
                self._lost_race(r)
                return
            pkg.status, pkg.carrier, pkg.claim = CARRIED, r.id, r.id
            pkg.chasers -= 1
            self.open.remove(pkg)
            r.carrying, r.target_pkg = pkg, None
            r.state, r.target, r.dwell = TO_DROPOFF, pkg.drop, cfg.dwell
            self._set_budget(r)
        elif r.state == TO_DROPOFF:
            self._deliver(r)
        elif r.state == TO_CHARGER:
            r.state, r.queue_t = QUEUED, self.t
        elif r.state == TO_STATION:
            r.state, r.idle_until = IDLE, self.t + (cfg.manual_hold if r.manual else cfg.wait_ticks)
            r.manual = False

    def _set_budget(self, r: Robot) -> None:
        r.hops = 0
        r.hop_budget = int(2.0 * self.floor.tt[r.node, r.target] / float(self.floor.free_time.mean())) + 4

    def _deliver(self, r: Robot) -> None:
        cfg, m, pkg = self.cfg, self.m, r.carrying
        late = self.t - pkg.deadline
        factor = 1.0 if late <= 0 else max(cfg.late_floor, 1.0 - late / cfg.late_window)
        value = cfg.priority_value[pkg.priority] * factor
        pkg.status, pkg.delivered_at = DELIVERED, self.t
        m["delivered"] += 1
        m["on_time"] += late <= 0
        m["value"] += value
        m["delivery_time"] += self.t - pkg.created
        m["lateness"] += max(0.0, late)
        if pkg.priority == 2:
            m["urgent"] += 1
            m["urgent_on_time"] += late <= 0
        if pkg.redistributed:
            m["redistributed_delivered"] += 1
        self._reward(r, value)
        r.delivered += 1
        r.carrying, r.state, r.dwell = None, IDLE, cfg.dwell
        self._event("deliver", f"R{r.id + 1} delivered P{pkg.id} ({PRIORITY_NAMES[pkg.priority]}"
                               f"{', late' if late > 0 else ''})")

    def fail(self, r: Robot, cause: str) -> None:
        """Take a robot out of service and hand its work back to the fleet."""
        cfg, m = self.cfg, self.m
        if r.state == FAILED:
            return
        where = r.to if r.edge >= 0 else r.node
        if r.edge >= 0:
            self.lanes[(r.edge, r.dir)].remove(r)
        if r.state in (QUEUED, CHARGING) and r in self.charging.get(r.node, ()):
            self.charging[r.node].remove(r)
        released = None
        if r.carrying is not None:
            released = r.carrying
            released.status, released.carrier, released.claim, released.pickup = OPEN, None, None, where
            self.open.append(released)
        elif r.target_pkg is not None:
            released = r.target_pkg
            released.chasers -= 1
            if released.claim == r.id:
                released.claim = None
            if released.status != OPEN:      # somebody else already has it
                released = None
        if released is not None:
            released.redistributed += 1
            m["redistributed"] += 1
        r.carrying, r.target_pkg = None, None
        r.state, r.edge, r.node, r.prev, r.dwell = FAILED, -1, where, -1, 0
        r.failures += 1
        r.fail_cause = cause
        m["failures"] += 1
        if cause == "battery":
            m["stranded"] += 1
            r.battery = 0.0
            r.repair_t = self.t + cfg.strand_recovery
            self._reward(r, -cfg.strand_penalty)
        else:
            r.repair_t = self.t + cfg.repair_time
        self._event("fail", f"R{r.id + 1} {'ran flat' if cause == 'battery' else 'broke down'}"
                            f"{f' - P{released.id} back in the pool' if released is not None else ''}")

    def _service(self) -> None:
        cfg, floor = self.cfg, self.floor
        t = self.t
        for r in self.robots:
            state = r.state
            if state == FAILED:
                if t >= r.repair_t:
                    r.node = int(floor.nearest_station[r.node])
                    r.state, r.battery, r.idle_until = IDLE, 0.8 * cfg.battery_capacity, t
                    self._event("repair", f"R{r.id + 1} back in service at {self.place(r.node)}")
                continue
            if r.edge < 0:
                r.battery -= cfg.e_idle
            if r.dwell > 0:
                r.dwell -= 1
                if r.dwell == 0 and state == TO_DROPOFF:
                    self._depart(r)
            elif state == QUEUED:
                bay = self.charging[r.node]
                if len(bay) < cfg.charger_slots:
                    bay.append(r)
                    r.state = CHARGING
                    self.m["charges"] += 1
                else:
                    self.m["queue_wait"] += 1
            elif state == CHARGING:
                r.battery = min(cfg.battery_capacity, r.battery + cfg.charge_rate)
                if r.battery >= cfg.charge_target * cfg.battery_capacity:
                    self.charging[r.node].remove(r)
                    r.state = IDLE

    # ------------------------------------------------------- task decisions
    def charger_load(self) -> dict[int, float]:
        load = {c: float(len(bay)) for c, bay in self.charging.items()}
        for r in self.robots:
            if r.state == QUEUED or r.state == TO_CHARGER:
                node = r.node if r.state == QUEUED else r.target
                load[node] += 1.0
        return load

    def best_charger(self, node: int, load: dict[int, float] | None = None) -> int:
        load = load or self.charger_load()
        tt = self.floor.tt
        return min(self.floor.chargers, key=lambda c: tt[node, c] + 8.0 * max(0.0, load[c] - self.cfg.charger_slots + 1))

    def pending(self):
        """Idle robots that need a task decision: [(robot, feats, mask, options)]."""
        t, cfg, floor = self.t, self.cfg, self.floor
        idle = [r for r in self.robots if r.state == IDLE and r.dwell == 0 and r.idle_until <= t]
        if not idle or self.done:
            return []
        tt = floor.tt
        # When and where will each robot next be free?  (for the contention feature)
        nodes = np.zeros(self.n, dtype=np.int64)
        times = np.full(self.n, 1e6)
        for r in self.robots:
            here = r.to if r.edge >= 0 else r.node
            if r.state == IDLE or r.state == TO_STATION:
                nodes[r.id], times[r.id] = here, 0.0
            elif r.state == TO_DROPOFF:
                nodes[r.id], times[r.id] = r.target, tt[here, r.target] + cfg.dwell
            elif r.state == CHARGING:
                nodes[r.id] = here
                times[r.id] = (cfg.charge_target * cfg.battery_capacity - r.battery) / cfg.charge_rate
        auction = cfg.protocol == "auction"
        pool = [p for p in self.open if p.claim is None] if auction else list(self.open)
        load = self.charger_load()
        urgent_frac = sum(p.priority == 2 for p in pool) / len(pool) if pool else 0.0
        idle_frac = sum(r.state == IDLE for r in self.robots) / self.n
        rush = float(self.traffic.mult.mean() - 1.0)
        mult = self.traffic.mult
        out = []
        K = self.K
        for r in idle:
            n = r.node
            feats = np.zeros((K, FEATURES), dtype=np.float32)
            mask = np.zeros(K, dtype=bool)
            options: list = [None] * K
            cands = pool
            if len(pool) > cfg.k_tasks:
                cands = sorted(pool, key=lambda p: tt[n, p.pickup] - 6.0 * p.priority - 0.05 * (t - p.created))[:cfg.k_tasks]
            if cands:
                pick = np.fromiter((p.pickup for p in cands), dtype=np.int64, count=len(cands))
                drop = np.fromiter((p.drop for p in cands), dtype=np.int64, count=len(cands))
                t_pick, t_del = tt[n, pick], tt[pick, drop]
                need = (cfg.e_dist * (floor.dist[n, pick] + cfg.carry_factor * floor.dist[pick, drop] + floor.dist_to_charger[drop])
                        + cfg.e_tick * 1.4 * (t_pick + t_del + floor.to_charger[drop]))
                others = times[:, None] + tt[nodes][:, pick]
                closer = (others < t_pick[None, :] - 1e-9).sum(axis=0)
                k = len(cands)
                feats[:k, 0] = 1.0
                feats[:k, 3] = t_pick / TIME_NORM
                feats[:k, 4] = t_del / TIME_NORM
                feats[:k, 10] = np.clip((r.battery - need) / cfg.battery_capacity, -1.0, 1.0)
                feats[:k, 8] = closer / 3.0
                feats[:k, 12] = floor.to_charger[drop] / TIME_NORM
                for i, p in enumerate(cands):
                    row = feats[i]
                    row[5] = p.priority / 2.0
                    row[6] = min(1.0, max(-1.0, (p.deadline - t - t_pick[i] - t_del[i]) / TIME_NORM))
                    row[7] = min(2.0, (t - p.created) / 100.0)
                    row[9] = min(2.0, p.chasers / 2.0)
                    edges = floor.nbrs[p.pickup]
                    row[11] = (sum(mult[e] for _, e, _ in edges) / len(edges) - 1.0) / 3.0
                    options[i] = ("task", p)
                mask[:k] = r.battery >= need + 4.0
            feats[K - 2, 1] = 1.0
            feats[K - 1, 2] = 1.0
            options[K - 2], options[K - 1] = ("charge",), ("wait",)
            mask[K - 2] = r.battery < 0.85 * cfg.battery_capacity
            mask[K - 1] = True
            charger = self.best_charger(n, load)
            feats[:, 13] = r.battery / cfg.battery_capacity
            feats[:, 14] = min(1.5, len(pool) / 10.0)
            feats[:, 15] = urgent_frac
            feats[:, 16] = tt[n, charger] / TIME_NORM
            feats[:, 17] = load[charger] / 3.0
            feats[:, 18] = idle_frac
            feats[:, 19] = rush
            out.append((r, feats, mask, options))
        return out

    def resolve(self, pending, score_list) -> None:
        """Turn scores into assignments under the configured protocol."""
        K = self.K
        scores = [np.where(p[2], np.asarray(s, dtype=np.float64), -np.inf) for p, s in zip(pending, score_list)]
        choice: dict[int, int] = {}
        if self.cfg.protocol == "auction":
            unresolved = list(range(len(pending)))
            taken: set[int] = set()
            for _ in range(4):
                bids: dict[int, list] = {}
                for i in unresolved:
                    options, s = pending[i][3], scores[i]
                    for a in range(K - 2):
                        if options[a] is not None and options[a][1].id in taken:
                            s[a] = -np.inf
                    a = int(np.argmax(s))
                    if a < K - 2:
                        bids.setdefault(options[a][1].id, []).append((s[a], -float(pending[i][1][a, 3]), i, a))
                    else:
                        choice[i] = a
                unresolved = []
                for pid, lst in bids.items():
                    lst.sort(reverse=True)
                    choice[lst[0][2]] = lst[0][3]
                    taken.add(pid)
                    unresolved.extend(b[2] for b in lst[1:])
                    self.m["conflicts"] += len(lst) - 1
                if bids:
                    self.m["auctions"] += 1
                if not unresolved:
                    break
            for i in unresolved:
                choice[i] = K - 1
        else:
            for i, s in enumerate(scores):
                choice[i] = int(np.argmax(s))
        for i, (r, feats, mask, options) in enumerate(pending):
            a = choice[i]
            self._record(r, HEAD_TASK, feats, mask, a)
            self._assign(r, options[a])

    def _assign(self, r: Robot, option) -> None:
        cfg, kind = self.cfg, option[0]
        if kind == "task":
            pkg = option[1]
            pkg.chasers += 1
            if cfg.protocol == "auction":
                pkg.claim = r.id
            r.state, r.target_pkg, r.target = TO_PICKUP, pkg, pkg.pickup
        elif kind == "charge":
            r.state, r.target = TO_CHARGER, self.best_charger(r.node)
        else:
            if self.floor.is_station[r.node]:
                r.idle_until = self.t + cfg.wait_ticks
                return
            r.state, r.target = TO_STATION, int(self.floor.nearest_station[r.node])
        self._set_budget(r)
        self._depart(r)

    # ------------------------------------------------------ operator control
    def _release(self, r: Robot) -> None:
        """Drop whatever order the robot was heading for, and leave any charging bay."""
        pkg = r.target_pkg
        if pkg is not None:
            pkg.chasers -= 1
            if pkg.claim == r.id:
                pkg.claim = None
            r.target_pkg = None
        if r.state in (QUEUED, CHARGING) and r in self.charging.get(r.node, ()):
            self.charging[r.node].remove(r)

    def _go(self, r: Robot, state: int, target: int) -> None:
        r.state, r.target, r.dwell = state, target, 0
        r.hops, r.hop_budget = 0, 99
        if r.edge < 0:                      # a robot in mid-aisle picks the new route at the next junction
            self._set_budget(r)
            self._depart(r)

    def can_command(self, r: Robot) -> str:
        """Empty string if the operator may redirect this robot, otherwise the reason why not."""
        if self.done:
            return "the shift is over"
        if r.state == FAILED:
            return "it is out of service"
        if r.carrying is not None:
            return "it is carrying an order"
        return ""

    def send(self, r: Robot, node: int) -> bool:
        """Operator override: send a free robot to any place on the floor."""
        if self.can_command(r):
            return False
        self._release(r)
        if r.edge < 0 and r.node == node:
            r.state, r.idle_until, r.manual = IDLE, self.t + self.cfg.manual_hold, False
        else:
            r.manual = True
            self._go(r, TO_STATION, node)
        self._event("operator", f"R{r.id + 1} sent to {self.place(node)}")
        return True

    def send_to_charger(self, r: Robot) -> bool:
        if self.can_command(r) or r.state in (QUEUED, CHARGING):
            return False
        self._release(r)
        charger = self.best_charger(r.to if r.edge >= 0 else r.node)
        if r.edge < 0 and r.node == charger:
            r.state, r.queue_t = QUEUED, self.t
        else:
            self._go(r, TO_CHARGER, charger)
        self._event("operator", f"R{r.id + 1} sent to {self.place(charger)}")
        return True

    def assign_package(self, r: Robot, pkg: Package) -> bool:
        """Operator override: give a specific open order to a specific robot."""
        if self.can_command(r) or pkg.status != OPEN:
            return False
        self._release(r)
        if self.cfg.protocol == "auction":
            for other in self.robots:        # whoever held the claim stands down
                if other is not r and other.target_pkg is pkg:
                    self._release(other)
                    if other.edge >= 0:
                        other.state, other.target = TO_STATION, other.to
                    else:
                        other.state = IDLE
            pkg.claim = r.id
        pkg.chasers += 1
        r.target_pkg = pkg
        if r.edge < 0 and r.node == pkg.pickup:
            r.state, r.target = TO_PICKUP, pkg.pickup
            self._at_target(r)
        else:
            self._go(r, TO_PICKUP, pkg.pickup)
        self._event("operator", f"R{r.id + 1} given P{pkg.id}")
        return True

    def repair(self, r: Robot) -> bool:
        if r.state != FAILED or self.done:
            return False
        r.repair_t = self.t
        return True

    # --------------------------------------------------------- experience
    def _record(self, r: Robot, head: int, feats, mask, action: int) -> None:
        if self.record and r.last is not None:
            self._emit(r, head, feats, mask, 0.0)
        r.last = (head, feats, mask, action)
        r.acc, r.mark, r.last_t = 0.0, self.team_cum, self.t

    def _emit(self, r: Robot, next_head, next_feats, next_mask, done: float) -> None:
        head, feats, mask, action = r.last
        w = self.cfg.team_weight
        reward = (1.0 - w) * r.acc + w * (self.team_cum - r.mark) / self.n
        self.transitions.append((head, feats, mask, action, reward, self.cfg.gamma ** (self.t - r.last_t),
                                 next_head, next_feats, next_mask, done))

    def finish(self) -> None:
        if self.done:
            return
        self.done = True
        cfg = self.cfg
        for pkg in self.packages:
            if pkg.status != DELIVERED:
                self.team_cum -= cfg.undelivered_penalty * cfg.priority_value[pkg.priority]
        if self.record:
            for r in self.robots:
                if r.last is not None:
                    self._emit(r, r.last[0], r.last[1], r.last[2], 1.0)

    def run(self) -> dict:
        while not self.done:
            self.step()
        return self.metrics()

    # -------------------------------------------------------------- report
    def place(self, node: int) -> str:
        return self.floor.place(node)

    def metrics(self) -> dict:
        m, cfg = self.m, self.cfg
        delivered = m["delivered"]
        per_robot = np.array([r.delivered for r in self.robots], dtype=np.float64)
        jain = float(per_robot.sum() ** 2 / (self.n * (per_robot ** 2).sum())) if per_robot.sum() > 0 else 0.0
        energy = sum(r.energy for r in self.robots)
        return dict(
            fleet_score=self.team_cum,
            delivered=delivered,
            created=len(self.packages),
            delivery_rate=delivered / max(1, len(self.packages)),
            on_time_rate=m["on_time"] / max(1, delivered),
            urgent_on_time_rate=m["urgent_on_time"] / max(1, m["urgent"]),
            mean_delivery_time=m["delivery_time"] / max(1, delivered),
            value=m["value"],
            energy=energy,
            energy_per_delivery=energy / max(1, delivered),
            distance=sum(r.distance for r in self.robots),
            congestion_delay=m["delay"] / max(1, m["moving_ticks"]),
            yields=m["yields"],
            wasted_trips=m["wasted_trips"],
            auction_conflicts=m["conflicts"],
            failures=m["failures"],
            stranded=m["stranded"],
            redistributed=m["redistributed"],
            redistributed_delivered=m["redistributed_delivered"],
            charges=m["charges"],
            queue_wait=m["queue_wait"],
            fairness=jain,
            individual=[r.total for r in self.robots],
        )
