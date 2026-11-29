"""Episode rollouts, serial or across a pool of worker processes.

Workers are NumPy-only: they never import torch, so spawning them on Windows is
cheap and they stay small.
"""

from __future__ import annotations

from dataclasses import replace
import multiprocessing as mp
import os

import numpy as np

from .floor import FloorConfig, WarehouseFloor, TrafficConfig
from .policy import NetSpec, make_controllers
from .sim import FleetSim, SimConfig

_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_FLOORS: dict[FloorConfig, WarehouseFloor] = {}

SCENARIOS = {
    # name: (SimConfig overrides, TrafficConfig overrides)
    "normal": ({}, {}),
    "rush": ({}, {"intensity": 1.8}),
    "breakdowns": ({"failure_rate": 0.002}, {}),
    "surge": ({"arrival_rate": 0.18}, {}),
}


def get_floor(config: FloorConfig) -> WarehouseFloor:
    floor = _FLOORS.get(config)
    if floor is None:
        floor = _FLOORS[config] = WarehouseFloor(config)
    return floor


def scenario_configs(sim: SimConfig, name: str = "normal") -> tuple[SimConfig, TrafficConfig]:
    sim_over, traffic_over = SCENARIOS[name]
    return replace(sim, **sim_over), replace(TrafficConfig(), **traffic_over)


def run_episode(job: dict) -> dict:
    """Run one episode described by a plain dict (so it pickles cheaply)."""
    floor = get_floor(job.get("floor", FloorConfig()))
    sim_cfg: SimConfig = job["sim"]
    controllers = make_controllers(job.get("kind", "neural"), sim_cfg.n_robots, job.get("genomes"),
                                   job.get("spec", NetSpec()), job.get("epsilon", 0.0), job["seed"])
    sim = FleetSim(floor, sim_cfg, controllers, seed=job["seed"], record=job.get("record", False),
                   traffic_config=job.get("traffic"))
    result = sim.run()
    result["tag"] = job.get("tag")
    if job.get("record") and sim.transitions:
        cols = list(zip(*sim.transitions))
        result["transitions"] = dict(
            head=np.asarray(cols[0], dtype=np.int8),
            feats=np.stack(cols[1]),
            mask=np.stack(cols[2]),
            action=np.asarray(cols[3], dtype=np.int64),
            reward=np.asarray(cols[4], dtype=np.float32),
            disc=np.asarray(cols[5], dtype=np.float32),
            next_head=np.asarray(cols[6], dtype=np.int8),
            next_feats=np.stack(cols[7]),
            next_mask=np.stack(cols[8]),
            done=np.asarray(cols[9], dtype=np.float32),
        )
    return result


class Runner:
    """Maps jobs over a process pool (or runs them inline with ``workers=1``)."""

    def __init__(self, workers: int = 0) -> None:
        if workers <= 0:
            workers = max(1, min(12, (os.cpu_count() or 2) - 1))
        self.workers = workers
        self.pool = None
        if workers > 1:
            # Workers run tiny matrix products; one BLAS thread each.  Without this
            # every worker reserves a thread pool sized for the whole machine
            # (~0.5 GB of commit apiece), which exhausts memory on a laptop.
            saved = {k: os.environ.get(k) for k in _THREAD_VARS}
            os.environ.update({k: "1" for k in _THREAD_VARS})
            try:
                self.pool = mp.get_context("spawn").Pool(workers)
            finally:
                for key, value in saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    def map(self, jobs: list[dict]) -> list[dict]:
        if self.pool is None:
            return [run_episode(job) for job in jobs]
        chunk = max(1, len(jobs) // (self.workers * 4))
        return self.pool.map(run_episode, jobs, chunksize=chunk)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
