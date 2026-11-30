"""Step 1: check that CartPole works, and measure a random agent as a baseline.

Run:  python check_env.py
"""
import json
import os

import gymnasium as gym
import numpy as np

N_EPISODES = 20

env = gym.make("CartPole-v1")
scores = []

# Play N_EPISODES episodes with random actions, recording each episode's total reward (steps survived) in scores
for episode in range(N_EPISODES):
    # reset() starts a new episode and gives the first observation: [cart position, cart velocity, pole angle, pole angular velocity]
    obs, info = env.reset(seed=episode)
    total_reward = 0.0
    done = False
    while not done:
        # Pick a random action: 0 = push left, 1 = push right  
        action = env.action_space.sample()
        # Do the action and see what happens
        obs, reward, terminated, truncated, info = env.step(action)
        # +1 point for every step the pole stays up
        total_reward += reward
        # Stop if the pole fell or the cart left the track, or if 500 steps have passed
        done = terminated or truncated
    scores.append(total_reward)
    print(f"episode {episode:2d}: score {total_reward:.0f}")

env.close()

# Average score and how much it varies across episodes, to compare against the trained agent later
mean, std = float(np.mean(scores)), float(np.std(scores))
print(f"\nRandom agent: mean {mean:.1f} ± {std:.1f} over {N_EPISODES} episodes (max possible: 500)")

# Save the baseline so the plots can draw it as a reference line.
os.makedirs("results", exist_ok=True)
with open("results/random_baseline.json", "w") as f:
    json.dump({"mean": mean, "std": std, "scores": scores}, f, indent=2)
