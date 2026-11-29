"""Evolutionary Reinforcement Learning (ERL) for the warehouse robot swarm.

The package implements a hybrid of a genetic algorithm over policy networks and
a gradient-based Double DQN learner that shares a replay buffer with the
population, following Khadka and Tumer's Evolutionary Reinforcement Learning.
Everything is NumPy only, so no deep-learning framework has to be installed.
"""

from .fields import DistanceFieldCache, build_free_mask, distance_field
from .observation import OBSERVATION_SIZE, ObservationBuilder
from .policy import QNetwork
from .rewards import ERLRewardConfig, RewardBreakdown
from .population import EvolutionConfig, evolve_population
from .replay import ReplayBuffer
from .learner import DoubleDQNLearner, LearnerConfig
from .fast_coordinator import FastPlanningCoordinator
from .env import ERLEnvConfig, MultiRobotERLEnv
from .rollout import RolloutResult, rollout_episode
from .policy_coordinator import PolicyDrivenCoordinator
from .trainer import ERLTrainer, TrainingConfig
from .evaluation import compare_controllers, evaluate_controller

__all__ = [
    "DistanceFieldCache",
    "DoubleDQNLearner",
    "ERLEnvConfig",
    "ERLRewardConfig",
    "ERLTrainer",
    "EvolutionConfig",
    "FastPlanningCoordinator",
    "LearnerConfig",
    "MultiRobotERLEnv",
    "OBSERVATION_SIZE",
    "ObservationBuilder",
    "PolicyDrivenCoordinator",
    "QNetwork",
    "ReplayBuffer",
    "RewardBreakdown",
    "RolloutResult",
    "TrainingConfig",
    "build_free_mask",
    "compare_controllers",
    "distance_field",
    "evaluate_controller",
    "evolve_population",
    "rollout_episode",
]
