# CartPole DQN

Teaching an agent to balance a pole on a moving cart, using Deep Q-Learning (DQN) from
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/) on Gymnasium's `CartPole-v1`.

![Trained DQN agent balancing the pole for the full 500 steps](videos/dqn-cartpole.gif)

*The trained agent keeps the pole up for the full 500 steps (10 seconds).*

## Quick start - How to run it

Requires Python 3 with these packages:

```bash
pip install "gymnasium[classic-control]" stable-baselines3 matplotlib pandas moviepy
```

Then run the steps in order:

```bash
python check_env.py    # random baseline
python train.py        # train the agent (a few minutes on a laptop CPU)
python evaluate.py     # test it and record a video
python plot.py         # draw the plots
python experiment.py   # optional: learning rate experiment (about 20-30 minutes)
```

## Results

Each agent played 20 episodes. An episode's **score** is the number of steps the pole stayed
up before falling (50 steps = 1 second). Episodes stop at 500 steps, so **500 is a perfect score**.

| Agent | How it chooses each move | Average score (out of 500) | Lowest – highest score | Average time balanced |
|---|---|---|---|---|
| Random agent | Pushes left or right at random | 20 ± 9 | 10 – 41 | 0.4 seconds |
| Trained DQN agent | Picks the move its trained network rates best | **500 ± 0** | 500 – 500 | 10 seconds (the limit) |

The "±" number is the standard deviation of the score between episodes. The random agent's scores varied a lot, while the trained agent reached the perfect 500 in all 20 episodes, so its variation is 0.

## How it works

### The task

A pole is mounted on a cart and at each step, the agent observes 4 numbers: cart position, cart velocity, pole angle, pole angular velocity, and selects one of two actions, **push left** or **push right**. For each step the pole remains upright the agent receives 1 point. The episode ends when the pole tips too far, the cart leaves the track, or 500 steps have passed. So the score is simply "how many steps the pole stayed balanced", and 500 is the maximum.

### The agent: DQN

DQN learns a neural network (two hidden layers of 256 neurons) that estimates, for each action,
how many points the agent can still expect to collect if it takes that action now. The agent
then picks the action with the highest estimate. Training relies on three ideas:

- **Exploration (epsilon-greedy):** at first the agent acts randomly, then gradually trusts
  its network more. Random actions fall from 100% to 4% over the first 16% of training.
- **Replay buffer:** Steps taken by the agent are stored in a buffer, and random samples are taken from that buffer and used to train the neural network. This reduces instability during training.
- **Target network:** a slowly updated copy of the network provides the learning targets, so
  the network is not chasing a target that moves with every update.

The agent trains for 50,000 steps using tuned settings from
[RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) (see `HYPERPARAMS` in `train.py`).
Every 5,000 steps it is tested on 10 episodes with no random actions, and the best version is
kept as `best_model.zip`.

## Project steps

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `check_env.py` | Plays 20 episodes with random actions as a baseline | `results/random_baseline.json` |
| 2 | `train.py` | Trains the DQN agent | `runs/main/` (models, logs) |
| 3 | `evaluate.py` | Tests the best model on 20 episodes and records a video | `videos/` |
| 4 | `plot.py` | Draws the learning curves | `plots/` |
| 5 | `experiment.py` | Trains 3 learning rates × 3 seeds and compares them | `runs/lr_*/`, `plots/lr_experiment.png` |

## Plots

All plots show the **episode score** (steps the pole stayed up) against the number of
**training steps**. The dashed line is the random agent (about 20) and the dotted line is
the maximum score (500).

### Learning curve

![DQN learning curve on CartPole-v1](plots/learning_curve.png)

This plot follows the main training run (`runs/main`):

- **Light blue line:** the score of each training episode. It is noisy because the agent still
  takes some random actions while training.
- **Dark blue line:** the average of the last 20 episodes, which shows the trend.
- **Orange dots:** the test scores taken every 5,000 steps (10 episodes, no random actions),
  which show the agent's real skill at that point.

**What it shows:** the agent quickly beats the random baseline, but doesn't have a smooth learning curve. Scores rise to around 250–350, collapse near 45k steps (test score 13), then recover
to a perfect 500 at the end. This instability is common with DQN, which it is why the best
model is saved during training instead of only keeping the final one.

### Learning rate experiment

![Effect of learning rate on DQN training](plots/lr_experiment.png)

This plot compares three learning rates: 10× lower than the tuned value (0.00023), the tuned
value (0.0023), and 10× higher (0.023). Each one is trained with 3 different random seeds,
because a single DQN run can be lucky or unlucky.

- **Each line:** the average of the 3 seeds (each seed's curve is first smoothed over its
  last 20 episodes).
- **Shaded band:** the range from the worst to the best seed, which shows how much the
  result depends on luck.

**What it shows:**

- **0.023 (green):** steps are too big and the network never settles. It barely beats the
  random agent.
- **0.0023 (orange):** learns, but becomes unstable after about 40k steps, and the wide band
  shows the seeds disagree a lot.
- **0.00023 (blue):** the most steady learner, and the best by the end (about 460 on average).

Surprisingly, the smaller learning rate did better than the "tuned" one within this
50,000-step budget. Note that these are training scores, which include 4% random actions,
so they are lower than the test scores.

