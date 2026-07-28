# PPO for Ms. Pac-Man with Custom Reward Shaping

A Reinforcement Learning project that trains an autonomous agent to play Atari **Ms. Pac-Man** using **Proximal Policy Optimization (PPO)** and a custom reward shaping strategy implemented with Gymnasium wrappers.

---

## Overview

The goal of this project is to investigate whether additional reward signals can guide a PPO agent toward safer and more effective behavior than relying solely on the environment's sparse rewards.

Instead of modifying the game itself, a custom Gymnasium wrapper augments the original Atari reward with additional incentives based on Pac-Man's movement relative to nearby ghosts.

---

## Features

- PPO implementation using Stable-Baselines3
- Atari Ms. Pac-Man environment (Gymnasium + ALE)
- Custom reward shaping
- Reward wrapper based on RAM state information
- Training and evaluation notebook
- Visual gameplay rendering

---

## Reward Shaping Strategy

The environment reward is preserved and supplemented with custom rewards.

The current implementation:

- Rewards Pac-Man for increasing the distance from the nearest ghost.
- Penalizes movement toward the nearest ghost.
- Applies a small penalty when Pac-Man remains stationary.

The final reward used during training is:

```
Total Reward = Environment Reward + Custom Reward
```

---

## Technologies

- Python
- Gymnasium
- Atari Learning Environment (ALE)
- Stable-Baselines3
- PyTorch
- NumPy
- Matplotlib

---

## Installation

```bash
git clone https://github.com/<username>/ppo-mspacman-reward-shaping.git

cd ppo-mspacman-reward-shaping

pip install -r requirements.txt
```

---

## Running

Open the notebook:

```
PPO_MsPacman_Custom_Reward.ipynb
```

Run all cells sequentially to:

1. Create the environment
2. Apply the custom reward wrapper
3. Train the PPO agent
4. Evaluate the trained model
5. Visualize gameplay

---

## Future Improvements

Possible future extensions include:

- Modular training scripts (`train.py`, `evaluate.py`)
- TensorBoard logging
- Hyperparameter optimization
- Reward shaping ablation studies
- Comparison against the baseline PPO agent

---

## Disclaimer

This repository is intended as an educational and experimental reinforcement learning project exploring reward shaping techniques rather than a benchmark implementation.