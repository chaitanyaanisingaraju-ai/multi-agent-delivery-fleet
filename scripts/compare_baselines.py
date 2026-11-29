"""Compare random, A*, and PPO controllers on equivalent seeded episodes."""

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
    parser.add_argument("--results-path", type=Path, default=ROOT / "results" / "baseline_comparison.csv")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    env = WarehouseNavigationEnv(config_path=args.config, max_episode_steps=args.max_episode_steps)
    all_results = []
    try:
        model = PPO.load(str(args.model_path), env=env)
        for controller, controller_model in (("random", None), ("astar", None), ("ppo", model)):
            summary, results = evaluate_controller(env, controller, args.episodes, args.seed, controller_model)
            all_results.extend(results)
            print(
                f"{controller:>6}: success={summary.success_rate:.2%}, "
                f"avg_reward={summary.average_reward:.3f}, "
                f"avg_steps={summary.average_episode_length:.2f}, "
                f"avg_path={summary.average_path_length:.2f}, "
                f"invalid={summary.total_invalid_actions}, collisions={summary.total_collisions}"
            )
    finally:
        env.close()
    save_results(all_results, args.results_path)
    print(f"Saved comparison results to {args.results_path}")
