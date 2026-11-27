"""
Train independent PPO agents on the multi-cell god-world.

Usage:
    python agents/train_ppo.py
    python agents/train_ppo.py --timesteps 800000
"""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env.cell_env import MultiCellEnv


def load_config(path: str = "config/default.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_env(config: dict, seed: int = 0):
    def _init():
        env = MultiCellEnv(config=config)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config["training"]

    total_timesteps = args.timesteps or train_cfg["total_timesteps"]
    device = args.device or train_cfg.get("device", "auto")

    model_dir = Path(train_cfg.get("model_dir", "models"))
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(train_cfg.get("tensorboard_log", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    env = DummyVecEnv([make_env(config, seed=train_cfg.get("seed", 42))])
    eval_env = DummyVecEnv([make_env(config, seed=train_cfg.get("seed", 42) + 100)])

    model = PPO(
        policy=train_cfg.get("policy", "MlpPolicy"),
        env=env,
        learning_rate=train_cfg.get("learning_rate", 3e-4),
        n_steps=train_cfg.get("n_steps", 2048),
        batch_size=train_cfg.get("batch_size", 64),
        n_epochs=train_cfg.get("n_epochs", 10),
        gamma=train_cfg.get("gamma", 0.995),
        ent_coef=train_cfg.get("ent_coef", 0.015),
        vf_coef=train_cfg.get("vf_coef", 0.5),
        max_grad_norm=train_cfg.get("max_grad_norm", 0.5),
        verbose=1,
        tensorboard_log=str(log_dir),
        device=device,
        seed=train_cfg.get("seed", 42),
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=train_cfg.get("save_freq", 50_000),
        save_path=str(model_dir),
        name_prefix="cell_colony_ppo",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=15_000,
        deterministic=True,
        render=False,
    )

    print(f"Training colony agents for {total_timesteps:,} timesteps...")
    print("God interface is active — curriculum can be added later.")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True,
    )

    final_path = model_dir / "cell_colony_ppo_final"
    model.save(str(final_path))
    print(f"\nTraining finished. Model saved to: {final_path}")

    # Quick colony evaluation
    print("\nRunning evaluation episode...")
    obs = eval_env.reset()
    total_reward = 0.0
    for t in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)
        total_reward += reward[0]
        if done[0]:
            break
    print(f"Evaluation total reward: {total_reward:.2f}")
    if len(info) > 0 and isinstance(info[0], dict):
        print("Final colony stats:", {k: info[0].get(k) for k in ["n_alive", "biomass", "stored", "structures"]})


if __name__ == "__main__":
    main()
