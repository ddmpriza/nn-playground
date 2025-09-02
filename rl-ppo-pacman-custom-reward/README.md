# PPO Ms. Pac-Man Agent with Custom Reward Function

Implementation of Proximal Policy Optimization (PPO) algorithm to train an RL agent playing Ms. Pac-Man with a sophisticated custom reward system.

## Project Overview

This project demonstrates reinforcement learning using Stable-Baselines3's PPO algorithm on the Ms. Pac-Man environment. The key innovation is a custom reward wrapper that provides intelligent incentives beyond the default game scoring.

## Custom Reward Features

The `CustomPacmanRewardWrapper` implements:

- **Movement Penalty**: -0.1 reward for inactivity to encourage exploration
- **Ghost Distance Rewards**: 
  - +0.5 for moving away from ghosts
  - -0.5 for approaching ghosts
- **Enhanced Scoring**: Additional rewards proportional to score increases
- **Reward Clipping**: Rewards bounded between [-1.0, 1.0] for training stability

## Architecture

- **Algorithm**: PPO (Proximal Policy Optimization)
- **Policy Network**: CNN (processes screen pixels)
- **Frame Stacking**: 4 consecutive frames for temporal context
- **Environment**: ALE/MsPacman-v5 via Gymnasium

## Training Details

- **Total Timesteps**: 200,000
- **Observation Space**: (210, 160, 3) RGB frames → (84, 84, 4) grayscale stacked
- **Action Space**: 9 possible discrete actions
- **Evaluation**: 5 episodes with human rendering