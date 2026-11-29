"""Episode rollouts for population members, serial or across worker processes.

Constructing a warehouse coordinator costs far more than running an episode in
it, so each worker process keeps one environment alive and merely resets it
between rollouts.  The functions here are deliberately module level and take
plain arrays: that is what lets them be pickled for Windows' ``spawn`` start
method, which is the only multiprocessing mode available on the target machine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .env import ERLEnvConfig, MultiRobotERLEnv
from .policy import QNetwork

#: One cached environment per worker process, keyed by scenario.
_ENVIRONMENT_CACHE: dict[tuple, MultiRobotERLEnv] = {}


@dataclass
class RolloutResult:
    """Outcome of one episode played by one individual."""

    index: int
    fitness: float
    metrics: dict[str, Any]
    states: np.ndarray | None = None
    actions: np.ndarray | None = None
    rewards: np.ndarray | None = None
    next_states: np.ndarray | None = None
    dones: np.ndarray | None = None
    transition_count: int = 0

    def transitions(self) -> tuple[np.ndarray, ...] | None:
        """Return the stored transitions, or ``None`` when none were collected."""
        if self.states is None or self.transition_count == 0:
            return None
        return (self.states, self.actions, self.rewards, self.next_states, self.dones)

    @property
    def completion_rate(self) -> float:
        return float(self.metrics.get("completion_rate", 0.0))


@dataclass
class RolloutRequest:
    """A single unit of work: play ``parameters`` on ``env_config`` at ``seed``."""

    index: int
    parameters: np.ndarray
    env_config: ERLEnvConfig
    seed: int
    hidden_sizes: tuple[int, ...] = (64, 64)
    epsilon: float = 0.0
    collect_transitions: bool = True
    action_seed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def _environment_key(env_config: ERLEnvConfig) -> tuple:
    return (
        env_config.robot_count,
        env_config.max_episode_steps,
        env_config.initial_battery,
        env_config.dynamic_obstacles,
        str(env_config.config_path) if env_config.config_path else None,
    )


def get_environment(env_config: ERLEnvConfig) -> MultiRobotERLEnv:
    """Return a process-local environment for this scenario, building it once."""
    key = _environment_key(env_config)
    environment = _ENVIRONMENT_CACHE.get(key)
    if environment is None:
        environment = MultiRobotERLEnv(env_config)
        _ENVIRONMENT_CACHE[key] = environment
    else:
        # Reward weights may be tuned between generations; the expensive part
        # (the coordinator and its warehouse) is what we are reusing.
        environment.config.reward = env_config.reward
    return environment


def rollout_episode(request: RolloutRequest) -> RolloutResult:
    """Play one episode and optionally return its transitions for the learner."""
    environment = get_environment(request.env_config)
    network = QNetwork(
        environment.observation_size,
        environment.action_count,
        request.hidden_sizes,
        parameters=request.parameters,
    )
    rng = np.random.default_rng(request.action_seed)

    observation = environment.reset(seed=request.seed)
    robot_count = environment.robot_count
    capacity = environment.config.max_episode_steps * robot_count

    if request.collect_transitions:
        states = np.zeros((capacity, environment.observation_size), dtype=np.float32)
        next_states = np.zeros((capacity, environment.observation_size), dtype=np.float32)
        actions_log = np.zeros(capacity, dtype=np.int64)
        rewards_log = np.zeros(capacity, dtype=np.float32)
        dones_log = np.zeros(capacity, dtype=np.float32)
    stored = 0

    done = False
    while not done:
        actions = network.act_epsilon_greedy(observation, request.epsilon, rng)
        next_observation, rewards, done, info = environment.step(actions)
        if request.collect_transitions:
            controlled = info["policy_controlled"]
            count = int(controlled.sum())
            if count:
                end = stored + count
                states[stored:end] = observation[controlled]
                next_states[stored:end] = next_observation[controlled]
                actions_log[stored:end] = actions[controlled]
                rewards_log[stored:end] = rewards[controlled]
                # A robot that just reached its goal is terminal for its own
                # value estimate, even though the episode continues for others.
                dones_log[stored:end] = np.asarray(info["completed"], dtype=np.float32)[controlled]
                stored = end
        observation = next_observation

    result = RolloutResult(
        index=request.index,
        fitness=environment.fitness(),
        metrics=_compact_metrics(environment.episode_metrics()),
        transition_count=stored,
    )
    if request.collect_transitions and stored:
        result.states = states[:stored]
        result.next_states = next_states[:stored]
        result.actions = actions_log[:stored]
        result.rewards = rewards_log[:stored]
        result.dones = dones_log[:stored]
    return result


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep only the scalar metrics worth shipping back from a worker process."""
    keys = (
        "completion_rate",
        "completed_robots",
        "total_steps",
        "total_distance",
        "total_conflicts",
        "total_invalid_movements",
        "total_blocked_movements",
        "total_energy_consumed",
        "total_energy_charged",
        "completed_charging_sessions",
        "emergency_events",
        "average_battery",
        "minimum_battery",
        "robots_unable_to_reach_station",
        "path_invalidations",
        "successful_replans",
        "failed_replans",
        "episode_reward",
        "episode_steps",
        "fitness",
    )
    compact = {key: metrics[key] for key in keys if key in metrics}
    compact["reward_breakdown"] = metrics.get("reward_breakdown", {})
    return compact


def evaluate_population(
    population: list[np.ndarray],
    env_config: ERLEnvConfig,
    seed: int,
    *,
    hidden_sizes: tuple[int, ...] = (64, 64),
    epsilon: float = 0.0,
    collect_transitions: bool = True,
    pool: Any | None = None,
    action_seed: int = 0,
) -> list[RolloutResult]:
    """Evaluate every individual on the same episode seed.

    Sharing one seed across the population is a variance-reduction trick known
    as common random numbers: every policy faces the identical warehouse layout,
    start positions and goals, so fitness differences reflect the policies
    rather than the luck of the draw.
    """
    requests = [
        RolloutRequest(
            index=index,
            parameters=genome,
            env_config=env_config,
            seed=seed,
            hidden_sizes=hidden_sizes,
            epsilon=epsilon,
            collect_transitions=collect_transitions,
            action_seed=action_seed + index,
        )
        for index, genome in enumerate(population)
    ]
    if pool is None:
        results = [rollout_episode(request) for request in requests]
    else:
        results = pool.map(rollout_episode, requests)
    results.sort(key=lambda item: item.index)
    return results
