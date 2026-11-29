"""Load ERL training settings from YAML into the typed configuration objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .env import ERLEnvConfig
from .learner import LearnerConfig
from .population import EvolutionConfig
from .rewards import ERLRewardConfig
from .trainer import TrainingConfig

DEFAULT_ERL_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "erl_config.yaml"


def _filtered(section: dict[str, Any], cls) -> dict[str, Any]:
    """Keep only the keys the dataclass actually declares.

    An unknown key in the YAML is far more likely to be a typo than a feature,
    so it is reported rather than silently ignored.
    """
    known = set(cls.__dataclass_fields__)
    unknown = set(section) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {', '.join(sorted(unknown))}")
    return {key: value for key, value in section.items() if key in known}


def load_training_config(
    path: str | Path | None = None,
    warehouse_config_path: str | Path | None = None,
) -> TrainingConfig:
    """Build a :class:`TrainingConfig` from a YAML file."""
    source = Path(path) if path else DEFAULT_ERL_CONFIG
    with source.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    reward = ERLRewardConfig(**_filtered(raw.get("reward", {}) or {}, ERLRewardConfig))
    environment_raw = dict(raw.get("environment", {}) or {})
    # These two are supplied by this loader, not by the YAML file.
    environment_raw.pop("reward", None)
    environment_raw.pop("config_path", None)
    environment = ERLEnvConfig(
        **_filtered(environment_raw, ERLEnvConfig),
        reward=reward,
        config_path=warehouse_config_path,
    )
    evolution = EvolutionConfig(**_filtered(raw.get("evolution", {}) or {}, EvolutionConfig))
    learner = LearnerConfig(**_filtered(raw.get("learner", {}) or {}, LearnerConfig))

    training_raw = dict(raw.get("training", {}) or {})
    for nested in ("env", "evolution", "learner"):
        training_raw.pop(nested, None)
    if "hidden_sizes" in training_raw:
        training_raw["hidden_sizes"] = tuple(int(size) for size in training_raw["hidden_sizes"])
    if "validation_seeds" in training_raw:
        training_raw["validation_seeds"] = tuple(int(seed) for seed in training_raw["validation_seeds"])

    return TrainingConfig(
        **_filtered(training_raw, TrainingConfig),
        env=environment,
        evolution=evolution,
        learner=learner,
    )
