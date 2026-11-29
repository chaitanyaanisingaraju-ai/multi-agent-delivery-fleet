"""Stable-Baselines3 PPO training helpers for the single-agent environment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from .navigation_env import WarehouseNavigationEnv


def train_ppo(
    *,
    total_timesteps: int,
    seed: int,
    max_episode_steps: int,
    model_path: str | Path,
    log_path: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str = "auto",
) -> PPO:
    """Train and save a PPO model using a headless monitored environment."""
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    if max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive")
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    monitor_path = Path(log_path) if log_path is not None else None
    if monitor_path is not None:
        monitor_path.parent.mkdir(parents=True, exist_ok=True)
    env = WarehouseNavigationEnv(config_path=config_path, max_episode_steps=max_episode_steps)
    monitored_env = Monitor(env, filename=str(monitor_path) if monitor_path is not None else None)
    try:
        model = PPO(
            "MlpPolicy",
            monitored_env,
            verbose=0,
            seed=seed,
            device=device,
            n_steps=min(128, max_episode_steps),
            batch_size=min(64, max(8, min(128, max_episode_steps))),
            learning_rate=3e-4,
            policy_kwargs={"net_arch": [64, 64]},
        )
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
        model.save(str(model_file))
        metadata: dict[str, Any] = {
            "algorithm": "PPO",
            "policy": "MlpPolicy",
            "total_timesteps": total_timesteps,
            "seed": seed,
            "max_episode_steps": max_episode_steps,
            "model_path": str(model_file.with_suffix(".zip")),
        }
        with model_file.with_suffix(".json").open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2)
        return model
    finally:
        monitored_env.close()
