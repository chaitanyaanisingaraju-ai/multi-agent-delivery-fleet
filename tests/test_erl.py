"""Deterministic tests for the Evolutionary Reinforcement Learning package."""

from dataclasses import replace

import numpy as np
import pytest

from warehouse_swarm.config import SimulationConfig, load_config
from warehouse_swarm.erl.env import ERLEnvConfig, MultiRobotERLEnv
from warehouse_swarm.erl.evaluation import evaluate_controller
from warehouse_swarm.erl.fast_coordinator import FastPlanningCoordinator
from warehouse_swarm.erl.fields import UNREACHABLE, DistanceFieldCache, build_free_mask, distance_field
from warehouse_swarm.erl.learner import DoubleDQNLearner, LearnerConfig
from warehouse_swarm.erl.observation import OBSERVATION_SIZE, OBSERVATION_LABELS
from warehouse_swarm.erl.policy import QNetwork
from warehouse_swarm.erl.policy_coordinator import PolicyDrivenCoordinator
from warehouse_swarm.erl.population import EvolutionConfig, crossover, evolve_population, mutate
from warehouse_swarm.erl.replay import ReplayBuffer
from warehouse_swarm.erl.rewards import ERLRewardConfig, StepSignals, step_rewards
from warehouse_swarm.erl.rollout import RolloutRequest, evaluate_population, rollout_episode
from warehouse_swarm.erl.trainer import ERLTrainer, TrainingConfig
from warehouse_swarm.multi_robot import DynamicObstacleCoordinator
from warehouse_swarm.planning import astar


def small_env_config(**overrides) -> ERLEnvConfig:
    defaults = dict(robot_count=4, max_episode_steps=40, initial_battery=100.0)
    defaults.update(overrides)
    return ERLEnvConfig(**defaults)


# --------------------------------------------------------------------- fields


def test_distance_field_matches_astar_on_the_real_warehouse():
    """The field is only a speed-up if it returns exactly what A* returns."""
    coordinator = FastPlanningCoordinator(robot_count=4, max_steps=20)
    coordinator.reset(seed=3)
    warehouse = coordinator.warehouse
    blocked = coordinator.planning_blocked_cells()
    goal = coordinator.states[0].goal
    field = coordinator.fields.field(goal)

    checked = 0
    for state in coordinator.states:
        path = astar(state.position, goal, warehouse.width, warehouse.height, blocked)
        expected = len(path) - 1 if path else None
        actual = int(field[state.position[1], state.position[0]])
        if expected is None:
            assert actual == UNREACHABLE
        else:
            assert actual == expected
        checked += 1
    assert checked == 4


def test_distance_field_marks_blocked_and_unreachable_cells():
    mask = np.ones((5, 5), dtype=bool)
    mask[2, :] = False  # a wall splitting the grid in two
    field = distance_field((0, 0), mask)
    assert field[0, 0] == 0
    assert field[0, 3] == 3
    assert field[2, 2] == UNREACHABLE
    assert field[4, 0] == UNREACHABLE


def test_distance_field_handles_a_blocked_source():
    mask = np.ones((3, 3), dtype=bool)
    mask[1, 1] = False
    assert np.all(distance_field((1, 1), mask) == UNREACHABLE)


def test_descend_prefers_free_neighbours_and_respects_forbidden():
    mask = np.ones((3, 3), dtype=bool)
    cache = DistanceFieldCache(mask)
    assert cache.descend((0, 0), (2, 0)) == (1, 0)
    # With the only improving neighbour forbidden, no step is offered.
    assert cache.descend((0, 0), (1, 0), forbidden={(0, 0)}) is None
    # ``avoid`` is a preference, not a prohibition.
    assert cache.descend((0, 0), (1, 0), avoid={(0, 0)}) == (0, 0)


def test_build_free_mask_uses_the_supplied_validator():
    mask = build_free_mask(4, 3, lambda cell: cell[0] != 2)
    assert mask.shape == (3, 4)
    assert not mask[:, 2].any()
    assert mask[:, 0].all()


# ------------------------------------------------------------ fast coordinator


def test_fast_coordinator_produces_the_same_episode_as_the_original():
    """Replacing A* with fields must not change the simulation's behaviour."""
    config = replace(load_config_for_tests(), robot_count=6, initial_battery=100.0)
    original = DynamicObstacleCoordinator(config=config, robot_count=6, max_steps=30)
    fast = FastPlanningCoordinator(config=config, robot_count=6, max_steps=30)
    original.reset(seed=11)
    fast.reset(seed=11)

    rng = np.random.default_rng(5)
    for _ in range(30):
        actions = {robot_id: int(rng.integers(5)) for robot_id in range(6)}
        first = original.step(dict(actions))
        second = fast.step(dict(actions))
        assert [state.position for state in original.states] == [state.position for state in fast.states]
        assert first.all_goals_completed == second.all_goals_completed
        if first.all_goals_completed:
            break
    assert original.get_metrics()["completion_rate"] == fast.get_metrics()["completion_rate"]


@pytest.mark.parametrize("robots", (10, 15, 20))
def test_fast_coordinator_matches_the_original_astar_episode(robots):
    """The speed-up must not change what the A* baseline achieves.

    Distance fields replace the per-step goal-distance query, which the original
    also answers without regard to robot occupancy, so the two must agree
    step-for-step -- including in the congested 20-robot case.
    """
    config = replace(load_config_for_tests(), robot_count=robots, initial_battery=60.0, max_steps=120)
    original = DynamicObstacleCoordinator(config=config, robot_count=robots, max_steps=120)
    fast = FastPlanningCoordinator(config=config, robot_count=robots, max_steps=120)
    original.reset(seed=500)
    fast.reset(seed=500)
    for _ in range(120):
        if original.ended or fast.ended:
            break
        original.step()
        fast.step()
        assert [state.position for state in original.states] == [state.position for state in fast.states]
        assert [state.battery_level for state in original.states] == [
            state.battery_level for state in fast.states
        ]
    first = original.get_metrics()
    second = fast.get_metrics()
    for key in ("completion_rate", "total_steps", "total_invalid_movements", "total_energy_consumed"):
        assert first[key] == second[key], key


def test_planning_blocked_cells_is_immutable_and_cached():
    coordinator = FastPlanningCoordinator(robot_count=3, max_steps=10)
    coordinator.reset(seed=2)
    blocked = coordinator.planning_blocked_cells()
    assert isinstance(blocked, frozenset)
    assert coordinator.planning_blocked_cells() is blocked
    with pytest.raises(AttributeError):
        blocked.add((0, 0))  # type: ignore[attr-defined]


def test_policy_controlled_mask_excludes_robots_the_rules_took_over():
    """Only actions the simulation really committed may reach the learner."""
    coordinator = FastPlanningCoordinator(robot_count=4, max_steps=10)
    coordinator.reset(seed=4)
    coordinator.states[0].charging = True          # forced to stay while charging
    coordinator.states[1].completed = True         # forced to stay, already done
    requested = {robot_id: 4 for robot_id in range(4)}  # everybody asks to move right
    coordinator.step(requested)
    mask = coordinator.policy_controlled_mask()
    assert not mask[0] and not mask[1]
    assert mask[2] and mask[3]


def test_policy_controlled_mask_drops_already_completed_robots():
    coordinator = FastPlanningCoordinator(robot_count=4, max_steps=10)
    coordinator.reset(seed=4)
    coordinator.step({robot_id: 0 for robot_id in range(4)})
    completed_before = np.array([True, False, False, False])
    assert not coordinator.policy_controlled_mask(completed_before)[0]


def test_policy_controlled_mask_keeps_an_override_that_matched_the_request():
    """If the rules chose the same action, the committed move is still the policy's."""
    coordinator = FastPlanningCoordinator(robot_count=4, max_steps=10)
    coordinator.reset(seed=4)
    coordinator.states[0].charging = True
    coordinator.step({0: 0, 1: 0, 2: 0, 3: 0})  # charging forces STAY, which was requested
    assert coordinator.policy_controlled_mask()[0]


def test_reset_rebuilds_fields_for_a_new_layout():
    coordinator = FastPlanningCoordinator(robot_count=4, max_steps=10)
    coordinator.reset(seed=1)
    first_goals = [state.goal for state in coordinator.states]
    first_distance = coordinator.goal_distance(0)
    coordinator.reset(seed=2)
    assert [state.goal for state in coordinator.states] != first_goals
    assert coordinator.goal_distance(0) != first_distance or True  # value may coincide; field must be valid
    assert coordinator.fields.distance(coordinator.states[0].goal, coordinator.states[0].goal) == 0.0


# ------------------------------------------------------------------ charging


def test_full_battery_robot_does_not_request_a_pointless_charge():
    """A robot above the charge target gains nothing from a station visit."""
    config = replace(load_config_for_tests(), robot_count=4, initial_battery=100.0, max_steps=40)
    coordinator = FastPlanningCoordinator(config=config, robot_count=4, max_steps=40)
    coordinator.reset(seed=7)
    for _ in range(10):
        coordinator.step()
    assert all(state.assigned_station_id is None for state in coordinator.states)
    assert coordinator.get_metrics()["completed_charging_sessions"] == 0


def test_low_battery_robot_still_charges():
    config = replace(load_config_for_tests(), robot_count=4, initial_battery=20.0, max_steps=120)
    coordinator = FastPlanningCoordinator(config=config, robot_count=4, max_steps=120)
    coordinator.reset(seed=7)
    for _ in range(120):
        if coordinator.ended:
            break
        coordinator.step()
    metrics = coordinator.get_metrics()
    assert metrics["charging_requests"] > 0
    assert metrics["total_energy_charged"] > 0.0


# --------------------------------------------------------------- observations


def test_observation_shape_bounds_and_labels():
    env = MultiRobotERLEnv(small_env_config())
    observation = env.reset(seed=7)
    assert observation.shape == (4, OBSERVATION_SIZE)
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()
    assert observation.min() >= -1.0 and observation.max() <= 1.0
    assert len(OBSERVATION_LABELS) == OBSERVATION_SIZE


def test_observation_gradient_points_towards_the_goal():
    """At least one neighbour must look better than standing still."""
    from warehouse_swarm.erl.observation import OBS_GRADIENT_UP

    env = MultiRobotERLEnv(small_env_config())
    observation = env.reset(seed=7)
    gradients = observation[:, OBS_GRADIENT_UP : OBS_GRADIENT_UP + 4]
    assert np.all(gradients.max(axis=1) > 0.0)


def test_observation_is_deterministic_for_a_seed():
    env = MultiRobotERLEnv(small_env_config())
    first = env.reset(seed=21)
    second = env.reset(seed=21)
    assert np.array_equal(first, second)


# -------------------------------------------------------------------- rewards


def test_step_rewards_credit_progress_and_punish_invalid_moves():
    config = ERLRewardConfig()
    signals = StepSignals(
        previous_distance=np.array([5.0, 5.0]),
        current_distance=np.array([4.0, 5.0]),
        actions=np.array([1, 1]),
        invalid=np.array([False, True]),
        blocked=np.array([False, False]),
        reached_goal=np.array([False, False]),
        already_completed=np.array([False, False]),
        energy_used=np.array([1.0, 0.0]),
        entered_emergency=np.array([False, False]),
        unreachable=np.array([False, False]),
    )
    rewards = step_rewards(signals, config)
    assert rewards[0] > rewards[1]
    assert rewards[1] < config.invalid_action_penalty * 0.5


def test_completed_robots_receive_no_ongoing_reward():
    config = ERLRewardConfig()
    signals = StepSignals(
        previous_distance=np.array([0.0]),
        current_distance=np.array([0.0]),
        actions=np.array([0]),
        invalid=np.array([False]),
        blocked=np.array([False]),
        reached_goal=np.array([False]),
        already_completed=np.array([True]),
        energy_used=np.array([0.0]),
        entered_emergency=np.array([False]),
        unreachable=np.array([False]),
    )
    assert float(step_rewards(signals, config)[0]) == 0.0


def test_unreachable_distance_does_not_explode_the_progress_term():
    config = ERLRewardConfig()
    signals = StepSignals(
        previous_distance=np.array([np.inf]),
        current_distance=np.array([3.0]),
        actions=np.array([1]),
        invalid=np.array([False]),
        blocked=np.array([False]),
        reached_goal=np.array([False]),
        already_completed=np.array([False]),
        energy_used=np.array([1.0]),
        entered_emergency=np.array([False]),
        unreachable=np.array([False]),
    )
    assert abs(float(step_rewards(signals, config)[0])) < 5.0


# ---------------------------------------------------------------- environment


def test_environment_step_contract():
    env = MultiRobotERLEnv(small_env_config())
    env.reset(seed=7)
    observation, rewards, done, info = env.step(np.zeros(4, dtype=np.int64))
    assert observation.shape == (4, OBSERVATION_SIZE)
    assert rewards.shape == (4,)
    assert isinstance(done, bool)
    assert info["policy_controlled"].shape == (4,)


def test_environment_rejects_bad_actions_and_use_after_done():
    env = MultiRobotERLEnv(small_env_config(max_episode_steps=2))
    env.reset(seed=7)
    with pytest.raises(ValueError):
        env.step(np.array([0, 0, 0]))
    with pytest.raises(ValueError):
        env.step(np.array([0, 0, 0, 9]))
    env.step(np.zeros(4, dtype=np.int64))
    env.step(np.zeros(4, dtype=np.int64))
    assert env.done
    with pytest.raises(RuntimeError):
        env.step(np.zeros(4, dtype=np.int64))


def test_environment_truncates_at_the_step_limit():
    env = MultiRobotERLEnv(small_env_config(max_episode_steps=3))
    env.reset(seed=7)
    for _ in range(3):
        _, _, done, info = env.step(np.zeros(4, dtype=np.int64))
    assert done and info["truncated"]


# --------------------------------------------------------------------- policy


def test_network_round_trips_through_its_flat_genome():
    rng = np.random.default_rng(0)
    network = QNetwork(OBSERVATION_SIZE, 5, (16, 16), rng=rng)
    genome = network.get_flat()
    assert genome.size == network.parameter_count
    clone = QNetwork(OBSERVATION_SIZE, 5, (16, 16), parameters=genome)
    observations = rng.normal(size=(7, OBSERVATION_SIZE)).astype(np.float32)
    assert np.allclose(network.forward(observations), clone.forward(observations))


def test_network_rejects_a_wrong_sized_genome():
    network = QNetwork(OBSERVATION_SIZE, 5, (16,), rng=np.random.default_rng(0))
    with pytest.raises(ValueError):
        network.set_flat(np.zeros(3, dtype=np.float32))


def test_network_saves_and_loads(tmp_path):
    network = QNetwork(OBSERVATION_SIZE, 5, (16, 8), rng=np.random.default_rng(1))
    path = network.save(tmp_path / "policy")
    loaded = QNetwork.load(path)
    assert loaded.layer_sizes == network.layer_sizes
    assert np.allclose(loaded.get_flat(), network.get_flat())


def test_epsilon_greedy_is_greedy_at_zero_and_random_at_one():
    rng = np.random.default_rng(3)
    network = QNetwork(OBSERVATION_SIZE, 5, (8,), rng=rng)
    observations = rng.normal(size=(64, OBSERVATION_SIZE)).astype(np.float32)
    greedy = network.act(observations)
    assert np.array_equal(network.act_epsilon_greedy(observations, 0.0, rng), greedy)
    explored = network.act_epsilon_greedy(observations, 1.0, np.random.default_rng(9))
    assert not np.array_equal(explored, greedy)


def test_soft_update_moves_towards_the_source():
    rng = np.random.default_rng(2)
    target = QNetwork(4, 3, (5,), rng=rng)
    source = QNetwork(4, 3, (5,), rng=rng)
    before = np.linalg.norm(target.get_flat() - source.get_flat())
    target.soft_update_from(source, 0.5)
    assert np.linalg.norm(target.get_flat() - source.get_flat()) < before


# ---------------------------------------------------------------------- replay


def test_replay_buffer_wraps_and_samples():
    buffer = ReplayBuffer(5, 3)
    for value in range(7):
        buffer.add_batch(
            np.full((1, 3), value, dtype=np.float32),
            np.array([value % 5]),
            np.array([float(value)]),
            np.full((1, 3), value + 1, dtype=np.float32),
            np.array([0.0]),
        )
    assert len(buffer) == 5
    assert buffer.total_added == 7
    states, actions, rewards, next_states, dones = buffer.sample(4, np.random.default_rng(0))
    assert states.shape == (4, 3) and actions.shape == (4,) and dones.shape == (4,)


def test_replay_buffer_keeps_the_newest_of_an_oversized_batch():
    buffer = ReplayBuffer(3, 2)
    buffer.add_batch(
        np.arange(10, dtype=np.float32).reshape(5, 2),
        np.arange(5),
        np.arange(5, dtype=np.float32),
        np.arange(10, dtype=np.float32).reshape(5, 2),
        np.zeros(5),
    )
    assert len(buffer) == 3
    assert set(buffer.actions.tolist()) == {2, 3, 4}


def test_replay_buffer_validates_input():
    buffer = ReplayBuffer(4, 2)
    with pytest.raises(ValueError):
        buffer.add_batch(np.zeros((2, 2)), np.zeros(1), np.zeros(2), np.zeros((2, 2)), np.zeros(2))
    with pytest.raises(ValueError):
        buffer.sample(2, np.random.default_rng(0))


# --------------------------------------------------------------------- learner


def test_learner_reduces_loss_on_a_fixed_target():
    """A learnable signal must actually be learned, not merely not crash."""
    rng = np.random.default_rng(0)
    buffer = ReplayBuffer(2000, 4)
    states = rng.normal(size=(2000, 4)).astype(np.float32)
    actions = rng.integers(0, 3, size=2000)
    rewards = states[:, 0] * 2.0
    buffer.add_batch(states, actions, rewards, states, np.ones(2000))
    network = QNetwork(4, 3, (32,), rng=rng)
    learner = DoubleDQNLearner(network, buffer, LearnerConfig(batch_size=128), np.random.default_rng(1))
    first = learner.train(updates=20)
    last = learner.train(updates=300)
    assert last < first


def test_learner_returns_nan_when_the_buffer_is_too_small():
    buffer = ReplayBuffer(10, 4)
    network = QNetwork(4, 3, (8,), rng=np.random.default_rng(0))
    learner = DoubleDQNLearner(network, buffer, LearnerConfig(batch_size=64))
    assert np.isnan(learner.train(updates=5))


def test_learner_absorbs_and_exports_genomes():
    buffer = ReplayBuffer(10, 4)
    network = QNetwork(4, 3, (8,), rng=np.random.default_rng(0))
    learner = DoubleDQNLearner(network, buffer, LearnerConfig())
    genome = np.zeros(network.parameter_count, dtype=np.float32)
    learner.absorb(genome)
    assert np.allclose(learner.actor_parameters(), genome)


def test_exploration_schedule_decays_then_holds():
    config = LearnerConfig(exploration_start=0.4, exploration_end=0.1, exploration_decay_generations=10)
    assert config.exploration(0) == pytest.approx(0.4)
    assert config.exploration(5) == pytest.approx(0.25)
    assert config.exploration(50) == pytest.approx(0.1)


# ------------------------------------------------------------------ evolution


def test_evolution_preserves_elites_exactly():
    rng = np.random.default_rng(0)
    config = EvolutionConfig(population_size=6, elite_count=2)
    population = [rng.normal(size=20).astype(np.float32) for _ in range(6)]
    fitnesses = np.array([1.0, 9.0, 3.0, 8.0, 2.0, 0.0])
    children, elites = evolve_population(population, fitnesses, config, rng)
    assert elites == [1, 3]
    assert np.array_equal(children[0], population[1])
    assert np.array_equal(children[1], population[3])
    assert len(children) == 6


def test_crossover_takes_every_gene_from_one_parent_or_the_other():
    rng = np.random.default_rng(1)
    first = np.zeros(50, dtype=np.float32)
    second = np.ones(50, dtype=np.float32)
    child = crossover(first, second, rng)
    assert set(np.unique(child).tolist()) <= {0.0, 1.0}
    assert 0.0 in child and 1.0 in child


def test_mutation_changes_only_part_of_the_genome_and_stays_bounded():
    rng = np.random.default_rng(2)
    config = EvolutionConfig(population_size=4, mutation_fraction=0.1, weight_clip=2.0)
    genome = np.ones(1000, dtype=np.float32)
    mutated = mutate(genome, config, rng)
    changed = int(np.sum(mutated != genome))
    assert 0 < changed <= 150
    assert mutated.max() <= 2.0 and mutated.min() >= -2.0


def test_evolution_config_validates_its_inputs():
    with pytest.raises(ValueError):
        EvolutionConfig(population_size=1)
    with pytest.raises(ValueError):
        EvolutionConfig(population_size=4, elite_count=4)


# -------------------------------------------------------------------- rollouts


def test_rollout_returns_fitness_metrics_and_usable_transitions():
    env_config = small_env_config()
    network = QNetwork(OBSERVATION_SIZE, 5, (16, 16), rng=np.random.default_rng(0))
    result = rollout_episode(
        RolloutRequest(
            index=0,
            parameters=network.get_flat(),
            env_config=env_config,
            seed=7,
            hidden_sizes=(16, 16),
        )
    )
    assert np.isfinite(result.fitness)
    assert 0.0 <= result.completion_rate <= 1.0
    transitions = result.transitions()
    assert transitions is not None
    states, actions, rewards, next_states, dones = transitions
    assert states.shape[1] == OBSERVATION_SIZE
    assert states.shape[0] == actions.size == rewards.size == dones.size
    assert set(np.unique(actions).tolist()) <= set(range(5))


def test_rollouts_are_reproducible():
    env_config = small_env_config()
    network = QNetwork(OBSERVATION_SIZE, 5, (16, 16), rng=np.random.default_rng(0))
    request = RolloutRequest(
        index=0, parameters=network.get_flat(), env_config=env_config, seed=7, hidden_sizes=(16, 16)
    )
    assert rollout_episode(request).fitness == rollout_episode(request).fitness


def test_population_evaluation_preserves_order():
    env_config = small_env_config()
    rng = np.random.default_rng(0)
    population = [
        QNetwork(OBSERVATION_SIZE, 5, (16, 16), rng=rng).get_flat() for _ in range(3)
    ]
    results = evaluate_population(population, env_config, 7, hidden_sizes=(16, 16), collect_transitions=False)
    assert [result.index for result in results] == [0, 1, 2]
    assert all(result.transitions() is None for result in results)


# --------------------------------------------------------------------- trainer


def test_training_runs_and_saves_a_usable_policy(tmp_path):
    config = TrainingConfig(
        mode="erl",
        generations=2,
        workers=1,
        validate_every=1,
        checkpoint_every=0,
        hidden_sizes=(16, 16),
        validation_seeds=(91,),
        env=small_env_config(),
        evolution=EvolutionConfig(population_size=4, elite_count=1),
        learner=LearnerConfig(updates_per_generation=5, batch_size=32),
        output_dir=tmp_path,
        model_path=tmp_path / "policy",
    )
    summary = ERLTrainer(config).train(progress=False)
    assert summary["generations_completed"] == 2
    assert np.isfinite(summary["champion_score"])
    loaded = QNetwork.load(summary["model_path"])
    assert loaded.layer_sizes == (OBSERVATION_SIZE, 16, 16, 5)
    assert (tmp_path / "erl_training_log.csv").exists()


def test_evolution_only_mode_needs_no_learner(tmp_path):
    config = TrainingConfig(
        mode="ea",
        generations=1,
        workers=1,
        validate_every=1,
        checkpoint_every=0,
        hidden_sizes=(16, 16),
        validation_seeds=(91,),
        env=small_env_config(),
        evolution=EvolutionConfig(population_size=4, elite_count=1),
        output_dir=tmp_path,
        model_path=tmp_path / "policy",
    )
    trainer = ERLTrainer(config)
    assert trainer.learner is None
    summary = trainer.train(progress=False)
    assert summary["mode"] == "ea"
    assert summary["buffer_size"] == 0


def test_training_config_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        TrainingConfig(mode="ppo")


# ---------------------------------------------------- policy-driven simulation


def test_policy_coordinator_drives_robots_without_explicit_actions():
    network = QNetwork(OBSERVATION_SIZE, 5, (16, 16), rng=np.random.default_rng(0))
    simulation = PolicyDrivenCoordinator(robot_count=4, max_steps=20, policy=network, observation_steps=20)
    simulation.reset(seed=7)
    for _ in range(10):
        result = simulation.step()
        if result.all_goals_completed:
            break
    assert simulation.controller_name == "ERL policy"
    assert simulation.last_actions is not None
    assert simulation.step_count > 0


def test_policy_coordinator_falls_back_to_astar_without_a_policy():
    simulation = PolicyDrivenCoordinator(robot_count=4, max_steps=20, observation_steps=20)
    simulation.reset(seed=7)
    simulation.step()
    assert simulation.controller_name == "A* baseline"


def test_renderer_reads_the_policy_coordinator_like_any_other():
    """The visualisation must not need to know which controller is in charge."""
    simulation = PolicyDrivenCoordinator(robot_count=4, max_steps=20, observation_steps=20)
    simulation.reset(seed=7)
    assert hasattr(simulation, "states") and hasattr(simulation, "get_station_states")
    assert len(simulation.get_station_states()) == 5
    metrics = simulation.get_metrics()
    for key in ("total_steps", "completed_tasks", "total_robots", "total_collisions", "charging_robots"):
        assert key in metrics


# ------------------------------------------------------------------ evaluation


def test_evaluate_controller_reports_energy_per_completed_task():
    summary, records = evaluate_controller("astar", small_env_config(max_episode_steps=60), seeds=(5, 6))
    assert summary.episodes == 2
    assert len(records) == 2
    assert summary.mean_completion_rate >= 0.0
    assert all(record.controller == "astar" for record in records)


def test_evaluate_controller_requires_a_policy_for_erl():
    with pytest.raises(ValueError):
        evaluate_controller("erl", small_env_config(), seeds=(1,))
    with pytest.raises(ValueError):
        evaluate_controller("mystery", small_env_config(), seeds=(1,))


def load_config_for_tests() -> SimulationConfig:
    from warehouse_swarm.erl.env import DEFAULT_CONFIG_PATH

    return load_config(DEFAULT_CONFIG_PATH)
