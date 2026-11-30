"""Step 2: train a DQN agent on CartPole and save it.

Run:  python train.py        (takes a few minutes on a laptop CPU)
"""
import os

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Tuned DQN settings for CartPole, from RL Baselines3 Zoo
HYPERPARAMS = dict(
    learning_rate=2.3e-3,                       # how big a step the network takes on each update
    batch_size=64,                              # past steps sampled from the replay buffer per update
    buffer_size=100_000,                        # how many past steps the replay buffer remembers
    learning_starts=1000,                       # act randomly for this many steps before learning
    gamma=0.99,                                 # how much future rewards count compared to immediate ones
    target_update_interval=10,                  # how often the target network copies the main one
    train_freq=256,                             # collect 256 steps, then ...
    gradient_steps=128,                         # ... do 128 network updates
    exploration_fraction=0.16,                  # epsilon falls from 1.0 over the first 16% of training ...
    exploration_final_eps=0.04,                 # ... down to 0.04 (4% random actions) and stays there
    policy_kwargs=dict(net_arch=[256, 256]),    # two hidden layers of 256 neurons
)
TOTAL_TIMESTEPS = 50_000

# Train one DQN agent and save it to runs/<run_name>; extra arguments override HYPERPARAMS.
def train(run_name, seed=0, **overrides):
    # Make a folder for this run's files
    run_dir = os.path.join("runs", run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Monitor records each finished training episode (reward, length, time) in run_dir/monitor.csv.
    env = Monitor(gym.make("CartPole-v1"), run_dir)

    # Create a separate test env: every 5,000 steps, play 10 episodes with no random actions and keep the best model
    eval_env = Monitor(gym.make("CartPole-v1"))
    eval_callback = EvalCallback(
        eval_env,
        eval_freq=5000,
        n_eval_episodes=10,
        best_model_save_path=run_dir,  # writes run_dir/best_model.zip
        log_path=run_dir,              # writes run_dir/evaluations.npz
        verbose=0,
    )

    # Build the DQN agent with the final settings, train it for TOTAL_TIMESTEPS, then save it
    params = {**HYPERPARAMS, **overrides}
    model = DQN("MlpPolicy", env, seed=seed, device="cpu", verbose=1, **params)
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_callback, log_interval=20)
    model.save(os.path.join(run_dir, "final_model"))

    # Clean up, show the best test score, and return the folder with this run's files
    env.close()
    eval_env.close()
    print(f"[{run_name}] best eval score during training: {eval_callback.best_mean_reward:.1f}")
    return run_dir


if __name__ == "__main__":
    train("main", seed=0)
