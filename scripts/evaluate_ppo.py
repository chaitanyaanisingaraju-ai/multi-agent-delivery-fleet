"""Evaluate a saved PPO warehouse-navigation model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.rl.evaluation import evaluate_controller, save_results
from warehouse_swarm.rl.navigation_env import WarehouseNavigationEnv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "warehouse_ppo.zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--results-path", type=Path, default=ROOT / "results" / "ppo_episodes.csv")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    env = WarehouseNavigationEnv(config_path=args.config, max_episode_steps=args.max_episode_steps)
    try:
        model = PPO.load(str(args.model_path), env=env)
        summary, results = evaluate_controller(env, "ppo", args.episodes, args.seed, model)
        save_results(results, args.results_path)
    finally:
        env.close()
    print(f"Episodes: {summary.episodes}")
    print(f"Success rate: {summary.success_rate:.2%}")
    print(f"Average reward: {summary.average_reward:.3f}")
    print(f"Minimum reward: {summary.minimum_reward:.3f}")
    print(f"Maximum reward: {summary.maximum_reward:.3f}")
    print(f"Average episode length: {summary.average_episode_length:.2f}")
    print(f"Average path length: {summary.average_path_length:.2f}")
    print(f"Total collisions: {summary.total_collisions}")
    print(f"Total invalid actions: {summary.total_invalid_actions}")
    print(f"Truncated episodes: {summary.truncated_episodes}")
    print(f"Saved episode results to {args.results_path}")
