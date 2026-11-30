"""Step 5: how does the learning rate change learning?

Trains 3 learning rates x 3 seeds = 9 agents (about 20-30 minutes on a laptop CPU),
then plots them together. Different random seeds can give very different DQN runs,
so each learning rate is trained 3 times. One run per value could be luck.

Run:  python experiment.py
"""
import os

from plot import plot_experiment
from train import train

LEARNING_RATES = [2.3e-4, 2.3e-3, 2.3e-2]  # 10x lower, the tuned value, 10x higher
SEEDS = [0, 1, 2]

if __name__ == "__main__":
    for lr in LEARNING_RATES:
        for seed in SEEDS:
            train(f"lr_{lr:g}_seed{seed}", seed=seed, learning_rate=lr)
    os.makedirs("plots", exist_ok=True)
    plot_experiment(LEARNING_RATES)
