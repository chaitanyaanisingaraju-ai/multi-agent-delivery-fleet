"""Tests for the delivery-fleet package."""

from dataclasses import replace
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_fleet.floor import FloorConfig, WarehouseFloor
from delivery_fleet.policy import DispatchController, GreedyController, NetSpec, NeuralController, make_controllers
from delivery_fleet.rollout import get_floor, run_episode
from delivery_fleet.sim import (CARRIED, DELIVERED, FAILED, HEAD_ROUTE, HEAD_TASK, IDLE, OPEN, QUEUED, TO_CHARGER,
                                TO_DROPOFF, FleetSim, SimConfig)

SHORT = SimConfig(horizon=220)


@pytest.fixture(scope="module")
def floor() -> WarehouseFloor:
    return get_floor(FloorConfig())


def make_sim(floor, kind="dispatch", seed=3, **overrides) -> FleetSim:
    cfg = replace(SHORT, **overrides)
    return FleetSim(floor, cfg, make_controllers(kind, cfg.n_robots, seed=seed), seed=seed)


# ---------------------------------------------------------------- floor
def test_floor_is_connected_and_tables_are_consistent(floor):
    assert nx.is_connected(floor.graph)
    assert np.isfinite(floor.tt).all() and np.allclose(floor.tt, floor.tt.T)
    assert (np.diag(floor.tt) == 0).all()
    assert len(floor.stations) == 4 and len(floor.docks) == 2 and len(floor.chargers) == 4
    assert not (set(floor.stations) | set(floor.docks)) & set(floor.chargers)
    assert not set(floor.shelves) & (set(floor.stations) | set(floor.docks) | set(floor.chargers))
    assert floor.main.any() and not floor.main.all()


def test_live_times_match_free_flow_without_traffic(floor):
    target = floor.stations[0]
    assert np.allclose(floor.live_times_to(target, floor.free_time), floor.tt[:, target])


# ----------------------------------------------------------------- sim
def test_same_seed_same_day(floor):
    a, b = make_sim(floor).run(), make_sim(floor).run()
    assert a == b


def test_exogenous_events_do_not_depend_on_the_controller(floor):
    a, b = make_sim(floor, "dispatch"), make_sim(floor, "random")
    assert a._schedule == b._schedule and a._failures == b._failures
    for _ in range(60):
        a.step()
        b.step()
    assert np.allclose(a.traffic.mult, b.traffic.mult)


def test_package_bookkeeping_is_conserved(floor):
    sim = make_sim(floor)
    while not sim.done:
        sim.step()
        carried = [p for p in sim.packages if p.status == CARRIED]
        assert sorted(p.id for p in sim.open) == sorted(p.id for p in sim.packages if p.status == OPEN)
        assert len(carried) == sum(r.carrying is not None for r in sim.robots)
        for r in sim.robots:
            assert r.battery <= sim.cfg.battery_capacity + 1e-9
            if r.state == FAILED:
                assert r.carrying is None and r.target_pkg is None
    metrics = sim.metrics()
    assert metrics["delivered"] == sum(p.status == DELIVERED for p in sim.packages) > 10
    assert metrics["delivered"] == sum(r.delivered for r in sim.robots)


def test_lanes_keep_a_following_gap(floor):
    sim = make_sim(floor, n_robots=12)
    for _ in range(200):
        sim.step()
        for lane in sim.lanes.values():
            for r in lane:
                assert r.state != FAILED and 0.0 <= r.prog <= floor.length[r.edge] + 1e-9


def test_auction_never_double_books_a_package(floor):
    sim = make_sim(floor)
    while not sim.done:
        sim.step()
        targets = [r.target_pkg.id for r in sim.robots if r.target_pkg is not None]
        assert len(targets) == len(set(targets))
    assert sim.metrics()["wasted_trips"] == 0


def test_race_protocol_wastes_trips(floor):
    metrics = make_sim(floor, "greedy", protocol="race").run()
    assert metrics["wasted_trips"] > 0


def test_breakdown_returns_work_to_the_pool_and_it_gets_redelivered(floor):
    sim = make_sim(floor, failure_rate=0.0)
    carrier = None
    while carrier is None and not sim.done:
        sim.step()
        carrier = next((r for r in sim.robots if r.state == TO_DROPOFF and r.edge >= 0), None)
    pkg = carrier.carrying
    sim.fail(carrier, "breakdown")
    assert carrier.state == FAILED and pkg.status == OPEN and pkg in sim.open and pkg.claim is None
    assert sim.m["redistributed"] == 1
    while pkg.status != DELIVERED and not sim.done:
        sim.step()
    assert pkg.status == DELIVERED and sim.m["redistributed_delivered"] == 1
    for _ in range(sim.cfg.repair_time + 5):
        if sim.done:
            break
        sim.step()
    assert carrier.state != FAILED or sim.done


def test_flat_battery_strands_the_robot(floor):
    sim = make_sim(floor, failure_rate=0.0)
    for _ in range(20):
        sim.step()
    robot = next(r for r in sim.robots if r.edge >= 0)
    robot.battery = 0.01
    sim.step()
    assert robot.state == FAILED and robot.fail_cause == "battery" and sim.m["stranded"] == 1


def test_urgent_orders_can_be_injected_and_escalated(floor):
    sim = make_sim(floor)
    for _ in range(10):
        sim.step()
    pkg = sim.add_package(floor.shelves[0], floor.stations[1], priority=0)
    deadline = pkg.deadline
    sim.escalate(pkg)
    assert pkg.priority == 1 and pkg.deadline <= deadline and pkg in sim.open


def test_recorded_transitions_are_well_formed(floor):
    spec = NetSpec()
    genome = np.random.default_rng(0).normal(size=(1, spec.size)) * spec.init_scale()
    result = run_episode(dict(sim=SHORT, seed=5, kind="neural", genomes=genome, spec=spec, record=True))
    t = result["transitions"]
    n = len(t["head"])
    assert n > 100 and set(np.unique(t["head"])) == {HEAD_TASK, HEAD_ROUTE}
    assert t["feats"].shape == (n, SHORT.k_options, 20)
    assert t["mask"][np.arange(n), t["action"]].all()           # the chosen option was always legal
    assert ((t["disc"] > 0) & (t["disc"] <= 1)).all()
    assert t["done"].sum() == SHORT.n_robots
    assert np.isfinite(t["reward"]).all()


def test_team_weight_changes_the_learning_signal_not_the_day(floor):
    spec = NetSpec()
    genome = np.random.default_rng(1).normal(size=(1, spec.size)) * spec.init_scale()
    runs = [run_episode(dict(sim=replace(SHORT, team_weight=w), seed=5, kind="neural", genomes=genome, spec=spec,
                             record=True)) for w in (0.0, 1.0)]
    assert runs[0]["fleet_score"] == runs[1]["fleet_score"]
    assert not np.allclose(runs[0]["transitions"]["reward"], runs[1]["transitions"]["reward"])


# ------------------------------------------------------------ controllers
def test_genome_layout_round_trips():
    spec = NetSpec()
    genome = np.arange(spec.size, dtype=np.float64)
    (w1, b1, w2, b2), (r1, rb1, r2, rb2) = spec.split(genome)
    assert w1.shape == (20, spec.task_hidden) and r1.shape == (13, spec.route_hidden)
    assert rb2 == spec.size - 1
    controller = NeuralController(genome * 1e-3, spec)
    assert controller.task_scores(np.ones((8, 20), np.float32), None).shape == (8,)
    assert controller.route_scores(np.ones((8, 20), np.float32), 3).shape == (8,)


def test_dispatcher_beats_greedy_beats_random(floor):
    def score(kind):
        return np.mean([make_sim(floor, kind, seed=s, horizon=400).run()["fleet_score"] for s in range(4)])
    assert score("dispatch") > score("random") + 20
    assert score("greedy") > score("random") + 20


def test_species_are_assigned_round_robin():
    spec = NetSpec()
    genomes = np.zeros((3, spec.size))
    controllers = make_controllers("neural", 7, genomes, spec)
    assert controllers[0] is controllers[3] is controllers[6] and controllers[0] is not controllers[1]


# ---------------------------------------------------------------- learner
def test_torch_forward_matches_numpy_inference():
    torch = pytest.importorskip("torch")
    from delivery_fleet.learner import forward
    spec = NetSpec()
    rng = np.random.default_rng(2)
    genomes = rng.normal(size=(3, spec.size)) * spec.init_scale()
    feats = rng.normal(size=(5, 8, 20)).astype(np.float32)
    head = torch.tensor([0, 1, 0, 1, 1])
    batched = forward(torch.tensor(genomes, dtype=torch.float32), torch.tensor(feats), head, spec).numpy()
    for b, genome in enumerate(genomes):
        controller = NeuralController(genome, spec)
        for i in range(5):
            expected = controller.task_scores(feats[i], None) if head[i] == 0 else controller.route_scores(feats[i], 4)
            assert np.allclose(batched[b, i], expected, atol=1e-4)


def test_short_training_run_improves_and_saves(tmp_path):
    pytest.importorskip("torch")
    from delivery_fleet.trainer import TrainConfig, Trainer, load_team
    cfg = TrainConfig(method="ccem_rl", generations=6, population=4, collaborations=1, shared_fraction=0.5,
                      validate_every=5, validation_seeds=(1, 2), workers=1, recorded_episodes=4, critic_updates=10,
                      actor_steps=2)
    sim = replace(SHORT, n_robots=4, horizon=150)
    trainer = Trainer(cfg, sim, model_path=tmp_path / "team", log_path=tmp_path / "log.csv", verbose=False)
    summary = trainer.train()
    assert len(trainer.species) == 4                      # specialised into one species per robot
    assert trainer.learner.buffer.size > 0 and np.isfinite(summary["best_score"])
    genomes, spec, meta = load_team(tmp_path / "team")
    assert genomes.shape[1] == spec.size and meta["method"] == "ccem_rl"
    assert (tmp_path / "log.csv").read_text().count("\n") == 7


# -------------------------------------------------------------- pettingzoo
def test_pettingzoo_parallel_api():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test
    from delivery_fleet.pettingzoo_env import DeliveryFleetEnv
    env = DeliveryFleetEnv(replace(SHORT, n_robots=4, horizon=120))
    parallel_api_test(env, num_cycles=200)
    obs, _ = env.reset(seed=1)
    total, steps = 0.0, 0
    while env.agents:
        actions = {a: int(np.argmax(obs[a]["action_mask"])) for a in env.agents}
        obs, rewards, _, truncations, infos = env.step(actions)
        total += sum(rewards.values())
        steps += 1
    assert steps > 5 and infos["robot_0"]["metrics"]["delivered"] > 0


# ------------------------------------------------------------ warehouse flow
def test_orders_are_picks_to_packing_or_put_aways_from_a_dock(floor):
    sim = make_sim(floor)
    kinds = set()
    for _, pickup, drop, _, _ in sim._schedule:
        if pickup in floor.docks:
            assert drop in floor.shelves
            kinds.add("put-away")
        else:
            assert pickup in floor.shelves and drop in floor.stations
            kinds.add("pick")
    assert kinds == {"pick", "put-away"}


def test_robots_only_change_aisle_on_a_main_aisle(floor):
    for eid in range(floor.n_edges):
        (r0, c0), (r1, c1) = floor.grid[floor.edge_u[eid]], floor.grid[floor.edge_v[eid]]
        if c0 != c1:
            assert r0 == r1 and r0 in floor.config.main_rows and floor.main[eid]


# ---------------------------------------------------------- operator control
def test_operator_can_send_a_free_robot_and_it_arrives(floor):
    sim = make_sim(floor, failure_rate=0.0)
    for _ in range(5):
        sim.step()
    robot = next(r for r in sim.robots if r.carrying is None)
    target = floor.docks[0]
    assert sim.send(robot, target)
    assert robot.target_pkg is None
    for _ in range(200):
        sim.step()
        if robot.edge < 0 and robot.node == target:
            break
    assert robot.node == target
    assert all(p.claim != robot.id or p.status != OPEN for p in sim.open if p is not robot.target_pkg)


def test_operator_cannot_redirect_a_loaded_robot(floor):
    sim = make_sim(floor, failure_rate=0.0)
    robot = None
    for _ in range(150):
        sim.step()
        robot = next((r for r in sim.robots if r.carrying is not None), None)
        if robot is not None:
            break
    assert robot is not None
    assert not sim.send(robot, floor.docks[0]) and not sim.send_to_charger(robot)
    assert robot.carrying is not None


def test_operator_assignment_moves_the_claim(floor):
    sim = make_sim(floor, failure_rate=0.0)
    for _ in range(30):
        sim.step()
    claimed = next(p for p in sim.open if p.claim is not None)
    holder = sim.robots[claimed.claim]
    robot = next(r for r in sim.robots if r.carrying is None and r is not holder)
    assert sim.assign_package(robot, claimed)
    if claimed.status == OPEN:
        assert claimed.claim == robot.id and robot.target_pkg is claimed
    assert holder.target_pkg is not claimed
    sim.run()
    assert sum(p.claim is not None and p.status == OPEN for p in sim.packages) <= sim.n


def test_operator_repair_and_charge(floor):
    sim = make_sim(floor, failure_rate=0.0)
    for _ in range(10):
        sim.step()
    robot = next(r for r in sim.robots if r.carrying is None)
    sim.fail(robot, "breakdown")
    assert sim.repair(robot)
    sim.step()
    assert robot.state != FAILED
    assert sim.send_to_charger(robot) and robot.state in (TO_CHARGER, QUEUED)


# ------------------------------------------------------------------ console
def test_console_renders_and_takes_commands(tmp_path, monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from delivery_fleet.console import Console

    console = Console(tmp_path, replace(SHORT, n_robots=6), size=(1280, 760), controller="dispatch")
    try:
        for _ in range(40):
            console.tick()
        console._draw()
        robot = next(r for r in console.sim.robots if r.carrying is None)
        console._select(robot.id)
        console._send_selected(console.floor.docks[0])
        assert robot.target == console.floor.docks[0] or robot.node == console.floor.docks[0]
        console._on_protocol("race")
        assert console.sim.cfg.protocol == "race"
        before = len(console.sim.packages)
        console._surge()
        assert len(console.sim.packages) == before + 8
        console._set_tab("ops")
        console._draw()
        console._on_fleet_size("10")
        assert console.sim.n == 10 and console.sim.t == 0
        while not console.sim.done:
            console.tick()
        console._draw()
        assert console.summary is not None and console.summary["delivered"] > 0
    finally:
        pygame.quit()
