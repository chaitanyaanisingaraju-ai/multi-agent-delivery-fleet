"""Load ``configs/fleet_config.yaml`` into the typed config objects."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import yaml

from .floor import FloorConfig
from .sim import SimConfig
from .trainer import TrainConfig


def _build(cls, values: dict | None):
    values = dict(values or {})
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} settings: {sorted(unknown)}")
    for key, value in values.items():
        if isinstance(value, list):          # YAML lists -> the tuples frozen dataclasses expect
            values[key] = tuple(tuple(v) if isinstance(v, list) else v for v in value)
    return cls(**values)


def load_fleet_config(path: Path | None = None) -> tuple[FloorConfig, SimConfig, TrainConfig]:
    data = {}
    if path is not None and Path(path).exists():
        data = yaml.safe_load(Path(path).read_text()) or {}
    return _build(FloorConfig, data.get("floor")), _build(SimConfig, data.get("fleet")), _build(TrainConfig, data.get("training"))
