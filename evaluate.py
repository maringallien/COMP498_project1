"""Step 3: load the trained agent, test it on 20 episodes, and record a video.

Run:  python evaluate.py
"""
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

MODEL_PATH = "runs/main/best_model.zip"
N_EPISODES = 20

model = DQN.load(MODEL_PATH, device="cpu")

# render_mode="rgb_array" makes the env draw each frame as an image so it can be filmed.
# RecordVideo films only the first episode (episode 0) and saves it in videos/.
env = gym.make("CartPole-v1", render_mode="rgb_array")
env = RecordVideo(env, video_folder="videos", name_prefix="dqn-cartpole",
                  episode_trigger=lambda episode_id: episode_id == 0)
env = Monitor(env)

# deterministic=True: always pick the best action, with no random exploration.
episode_rewards, _ = evaluate_policy(model, env, n_eval_episodes=N_EPISODES,
                                     deterministic=True, return_episode_rewards=True)
env.close()  # also finishes writing the video file

print("scores:", [int(r) for r in episode_rewards])
print(f"Trained agent: mean {np.mean(episode_rewards):.1f} ± {np.std(episode_rewards):.1f} "
      f"over {N_EPISODES} episodes (max possible: 500)")
print("video saved in videos/")
