"""Evaluation helpers for random, A*, and PPO controllers."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from stable_baselines3 import PPO

from ..planning import astar
from .navigation_env import ACTION_DELTAS, WarehouseNavigationEnv


@dataclass
class EpisodeResult:
    episode: int
    controller: str
    reward: float
    success: bool
    steps: int
    path_length: int
    invalid_actions: int
    collisions: int
    truncated: bool
    elapsed_seconds: float


@dataclass
class EvaluationSummary:
    controller: str
    episodes: int
    success_rate: float
    average_reward: float
    minimum_reward: float
    maximum_reward: float
    average_episode_length: float
    average_path_length: float
    total_invalid_actions: int
    total_collisions: int
    truncated_episodes: int


def evaluate_controller(
    env: WarehouseNavigationEnv,
    controller: str,
    episodes: int,
    seed: int,
    model: PPO | None = None,
) -> tuple[EvaluationSummary, list[EpisodeResult]]:
    """Evaluate a named controller over deterministic seeded episodes."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if controller == "ppo" and model is None:
        raise ValueError("A PPO model is required for the ppo controller")
    results: list[EpisodeResult] = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        start = tuple(env.start or env.robot.current_cell)
        previous_position = start
        path_length = 0
        total_reward = 0.0
        invalid_actions = 0
        collisions = 0
        started_at = time.perf_counter()
        for step in range(env.max_episode_steps):
            action = _select_action(env, controller, observation, model)
            observation, reward, terminated, truncated, info = env.step(action)
            position = tuple(env.robot.current_cell)
            path_length += int(position != previous_position)
            previous_position = position
            total_reward += reward
            invalid_actions += int(info["invalid_action"])
            collisions += int(info["collision"])
            if terminated or truncated:
                break
        results.append(
            EpisodeResult(
                episode=episode,
                controller=controller,
                reward=total_reward,
                success=bool(terminated and info["distance_to_goal"] == 0.0),
                steps=step + 1,
                path_length=path_length,
                invalid_actions=invalid_actions,
                collisions=collisions,
                truncated=bool(truncated),
                elapsed_seconds=time.perf_counter() - started_at,
            )
        )
    summary = EvaluationSummary(
        controller=controller,
        episodes=episodes,
        success_rate=sum(result.success for result in results) / episodes,
        average_reward=float(np.mean([result.reward for result in results])),
        minimum_reward=min(result.reward for result in results),
        maximum_reward=max(result.reward for result in results),
        average_episode_length=float(np.mean([result.steps for result in results])),
        average_path_length=float(np.mean([result.path_length for result in results])),
        total_invalid_actions=sum(result.invalid_actions for result in results),
        total_collisions=sum(result.collisions for result in results),
        truncated_episodes=sum(result.truncated for result in results),
    )
    return summary, results


def save_results(results: list[EpisodeResult], path: str | Path) -> None:
    """Write detailed episode results to CSV."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(asdict(results[0]).keys()) if results else list(EpisodeResult.__dataclass_fields__.keys()))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def _select_action(
    env: WarehouseNavigationEnv,
    controller: str,
    observation: np.ndarray,
    model: PPO | None,
) -> int:
    if controller == "random":
        return int(env.action_space.sample())
    if controller == "ppo":
        assert model is not None
        action, _ = model.predict(observation, deterministic=True)
        return int(action)
    if controller == "astar":
        assert env.warehouse is not None and env.robot is not None and env.goal is not None
        path = astar(env.robot.current_cell, env.goal, env.warehouse.width, env.warehouse.height, env.warehouse.blocked_cells)
        if not path or len(path) < 2:
            return 0
        dx = path[1][0] - path[0][0]
        dy = path[1][1] - path[0][1]
        for action, delta in ACTION_DELTAS.items():
            if delta == (dx, dy):
                return action
        return 0
    raise ValueError(f"Unknown controller: {controller}")
