"""Step 4: plot learning curves.

Run:  python plot.py
  -> plots/learning_curve.png  (the main run against the random baseline)
  -> plots/lr_experiment.png   (only if experiment.py has been run)
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3.common.results_plotter import load_results, ts2xy

# Colours: a colour-blind-safe categorical palette, plus greys for text and reference lines.
COLORS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
MAX_SCORE = 500


# Read a run's monitor.csv. Returns (timesteps, rewards): the total training steps
# when each episode ended, and its score.
def load_curve(run_dir):
    timesteps, rewards = ts2xy(load_results(run_dir), "timesteps")
    return timesteps, rewards


# Rolling average over the last `window` episodes, to show the trend under the noise.
def smooth(y, window=20):
    return pd.Series(y).rolling(window, min_periods=1).mean().to_numpy()


# Random agent's mean score, saved by check_env.py.
def random_baseline():
    with open("results/random_baseline.json") as f:
        return json.load(f)["mean"]


# Shared look: light grid, no top/right border, grey axis text.
def style(ax, title):
    ax.set_title(title, color=TEXT, loc="left", fontsize=12)
    ax.set_xlabel("Training steps", color=MUTED)
    ax.set_ylabel("Episode score (steps balanced)", color=MUTED)
    ax.set_ylim(0, MAX_SCORE * 1.08)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}k")


# Dashed line for the random agent, dotted line for the maximum possible score.
def reference_lines(ax):
    baseline = random_baseline()
    ax.axhline(baseline, color=MUTED, linestyle="--", linewidth=1.2,
               label=f"Random agent (mean {baseline:.0f})")
    ax.axhline(MAX_SCORE, color=MUTED, linestyle=":", linewidth=1.2, label="Maximum score (500)")


# Legend under the chart, so it never covers the data.
def add_legend(ax):
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)


def plot_learning_curve(run_dir="runs/main", out="plots/learning_curve.png"):
    timesteps, rewards = load_curve(run_dir)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(timesteps, rewards, color=COLORS[0], alpha=0.3, linewidth=0.8, label="Each training episode")
    ax.plot(timesteps, smooth(rewards), color=COLORS[0], linewidth=2, label="Average of last 20 episodes")
    # Add the test scores as dots (no random moves, so they show the agent's real skill)
    evals = np.load(os.path.join(run_dir, "evaluations.npz"))
    ax.plot(evals["timesteps"], evals["results"].mean(axis=1), "o", color=COLORS[1], markersize=7,
            markeredgecolor="white", label="Test score during training (10 episodes, no random moves)")
    reference_lines(ax)
    style(ax, "DQN learning curve on CartPole-v1")
    add_legend(ax)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


def plot_experiment(learning_rates, out="plots/lr_experiment.png"):
    """One line per learning rate: the average over seeds of each run's smoothed curve.
    The shaded band spans the worst to the best seed."""
    # Put every run on the same 200 step values so the seeds can be averaged
    grid = np.linspace(0, 50_000, 200)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for color, lr in zip(COLORS, learning_rates):
        curves = []
        for run_dir in sorted(glob.glob(f"runs/lr_{lr:g}_seed*")):
            timesteps, rewards = load_curve(run_dir)
            curves.append(np.interp(grid, timesteps, smooth(rewards)))
        curves = np.array(curves)
        label = f"learning rate {lr:g} ({len(curves)} seeds)"
        ax.fill_between(grid, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.15, linewidth=0)
        ax.plot(grid, curves.mean(axis=0), color=color, linewidth=2, label=label)
    reference_lines(ax)
    style(ax, "Effect of learning rate (mean of seeds; band = worst to best seed)")
    add_legend(ax)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)
    plot_learning_curve()
    if glob.glob("runs/lr_*"):
        from experiment import LEARNING_RATES
        plot_experiment(LEARNING_RATES)
