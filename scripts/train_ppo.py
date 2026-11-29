"""Train a Stable-Baselines3 PPO policy for warehouse navigation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.rl.training import train_ppo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=10_000, help="Training timesteps; use 64 for a smoke run")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "warehouse_ppo")
    parser.add_argument("--log-path", type=Path, default=ROOT / "results" / "ppo_monitor.csv")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    train_ppo(
        total_timesteps=args.timesteps,
        seed=args.seed,
        max_episode_steps=args.max_episode_steps,
        model_path=args.model_path,
        log_path=args.log_path,
        config_path=args.config,
        device=args.device,
    )
    print(f"Saved PPO model to {args.model_path.with_suffix('.zip')}")
    print(f"Saved training metadata to {args.model_path.with_suffix('.json')}")
