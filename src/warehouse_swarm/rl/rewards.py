"""Reward calculation for single-agent warehouse navigation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    step_penalty: float = -0.01
    progress_scale: float = 0.2
    invalid_action_penalty: float = -0.1
    stay_penalty: float = -0.02
    goal_reward: float = 10.0
    collision_penalty: float = -5.0


def calculate_reward(
    previous_distance: float,
    current_distance: float,
    *,
    invalid_action: bool,
    stayed: bool,
    reached_goal: bool,
    collision: bool,
    config: RewardConfig | None = None,
) -> tuple[float, dict[str, float]]:
    """Calculate reward and named components for one environment transition."""
    settings = config or RewardConfig()
    progress_reward = settings.progress_scale * (previous_distance - current_distance)
    step_penalty = settings.step_penalty
    invalid_action_penalty = settings.invalid_action_penalty if invalid_action else 0.0
    stay_penalty = settings.stay_penalty if stayed else 0.0
    goal_reward = settings.goal_reward if reached_goal else 0.0
    collision_penalty = settings.collision_penalty if collision else 0.0
    components = {
        "progress_reward": float(progress_reward),
        "step_penalty": float(step_penalty),
        "invalid_action_penalty": float(invalid_action_penalty),
        "stay_penalty": float(stay_penalty),
        "goal_reward": float(goal_reward),
        "collision_penalty": float(collision_penalty),
    }
    components["total_reward"] = float(sum(components.values()))
    return components["total_reward"], components
