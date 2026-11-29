from pathlib import Path

from stable_baselines3 import PPO

from warehouse_swarm.rl.evaluation import evaluate_controller, save_results
from warehouse_swarm.rl.navigation_env import WarehouseNavigationEnv
from warehouse_swarm.rl.training import train_ppo


def test_ppo_smoke_training_and_evaluation(tmp_path: Path):
    model_path = tmp_path / "smoke_model"
    monitor_path = tmp_path / "monitor.csv"
    model = train_ppo(
        total_timesteps=64,
        seed=13,
        max_episode_steps=20,
        model_path=model_path,
        log_path=monitor_path,
        device="cpu",
    )
    assert model_path.with_suffix(".zip").exists()
    assert model_path.with_suffix(".json").exists()
    assert monitor_path.exists()

    env = WarehouseNavigationEnv(max_episode_steps=20)
    try:
        loaded = PPO.load(str(model_path), env=env, device="cpu")
        summary, results = evaluate_controller(env, "ppo", episodes=2, seed=13, model=loaded)
        assert summary.episodes == 2
        assert len(results) == 2
        output_path = tmp_path / "episodes.csv"
        save_results(results, output_path)
        assert output_path.exists()
        assert all(result.controller == "ppo" for result in results)
    finally:
        env.close()
