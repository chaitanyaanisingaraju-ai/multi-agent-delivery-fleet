from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from warehouse_swarm.rl import WarehouseNavigationEnv


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "test_config.yaml"
    path.write_text(
        """warehouse:\n  width: 8\n  height: 8\n  shelf_rectangles: []\nsimulation:\n  robot_count: 1\n  obstacle_count: 0\n  random_seed: 3\nrobots:\n  radius: 0.32\n""",
        encoding="utf-8",
    )
    return path


def test_environment_spaces_and_reset(config_path: Path):
    env = WarehouseNavigationEnv(config_path=config_path, max_episode_steps=10)
    observation, info = env.reset(seed=42)
    assert isinstance(env, gym.Env)
    assert env.action_space == gym.spaces.Discrete(5)
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert observation.shape == env.observation_space.shape == (11,)
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()
    assert env.observation_space.contains(observation)
    assert {"robot_id", "start_position", "goal_position", "step", "distance_to_goal"} <= info.keys()


def test_all_actions_and_invalid_movement_are_safe(config_path: Path):
    env = WarehouseNavigationEnv(config_path=config_path, max_episode_steps=20, fixed_start=(1, 1), fixed_goal=(6, 6))
    env.reset(seed=1)
    for action in range(5):
        result = env.step(action)
        assert len(result) == 5
        assert result[0].dtype == np.float32
    env.reset(seed=1)
    before = tuple(env.robot.position)
    _, _, _, _, info = env.step(3)
    assert tuple(env.robot.position) == before
    assert info["invalid_action"] is True
    with pytest.raises(ValueError):
        env.step(5)


def test_fixed_positions_and_deterministic_reset(config_path: Path):
    env = WarehouseNavigationEnv(config_path=config_path, fixed_start=(1, 1), fixed_goal=(6, 6))
    first, first_info = env.reset(seed=99)
    second, second_info = env.reset(seed=99)
    assert np.array_equal(first, second)
    assert first_info["start_position"] == second_info["start_position"] == (1, 1)
    assert first_info["goal_position"] == second_info["goal_position"] == (6, 6)
    assert first_info["start_position"] not in env.warehouse.blocked_cells
    assert first_info["goal_position"] not in env.warehouse.blocked_cells
    assert first_info["start_position"] != first_info["goal_position"]


def test_boundary_and_goal_termination(config_path: Path):
    env = WarehouseNavigationEnv(config_path=config_path, max_episode_steps=10, fixed_start=(1, 1), fixed_goal=(1, 2))
    env.reset(seed=4)
    _, _, _, _, info = env.step(3)
    assert tuple(env.robot.position) == (1.0, 1.0)
    assert info["invalid_action"]
    _, _, terminated, truncated, info = env.step(2)
    assert terminated is True
    assert truncated is False
    assert info["distance_to_goal"] == 0.0


def test_maximum_step_truncation(config_path: Path):
    env = WarehouseNavigationEnv(config_path=config_path, max_episode_steps=1, fixed_start=(1, 1), fixed_goal=(6, 6))
    env.reset(seed=5)
    _, _, terminated, truncated, _ = env.step(0)
    assert terminated is False
    assert truncated is True
    with pytest.raises(RuntimeError):
        env.step(0)


def test_environment_checker(config_path: Path):
    env = WarehouseNavigationEnv(config_path=config_path, max_episode_steps=10)
    check_env(env, skip_render_check=True)
