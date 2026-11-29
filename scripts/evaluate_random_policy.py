"""Evaluate a random-action baseline without opening a Pygame window."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warehouse_swarm.rl import WarehouseNavigationEnv


def evaluate(episodes: int, max_steps: int, seed: int | None, config_path: Path | None) -> None:
    """Run random actions and print aggregate episode metrics."""
    rewards: list[float] = []
    lengths: list[int] = []
    successes = 0
    total_collisions = 0
    total_invalid_actions = 0
    env = WarehouseNavigationEnv(config_path=config_path, max_episode_steps=max_steps)
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=None if seed is None else seed + episode)
            del observation
            episode_reward = 0.0
            episode_invalid = 0
            episode_collisions = 0
            for step in range(max_steps):
                action = env.action_space.sample()
                _, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                episode_invalid += int(info["invalid_action"])
                episode_collisions += int(info["collision"])
                if terminated or truncated:
                    break
            rewards.append(episode_reward)
            lengths.append(step + 1)
            successes += int(terminated and info["distance_to_goal"] == 0.0)
            total_collisions += episode_collisions
            total_invalid_actions += episode_invalid
    finally:
        env.close()
    print(f"Episodes: {episodes}")
    print(f"Success rate: {successes / episodes:.2%}")
    print(f"Average reward: {sum(rewards) / episodes:.3f}")
    print(f"Minimum reward: {min(rewards):.3f}")
    print(f"Maximum reward: {max(rewards):.3f}")
    print(f"Average episode length: {sum(lengths) / episodes:.2f}")
    print(f"Total collisions: {total_collisions}")
    print(f"Total invalid actions: {total_invalid_actions}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("--episodes and --max-steps must be positive")
    evaluate(args.episodes, args.max_steps, args.seed, args.config)
