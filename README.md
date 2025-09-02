# Reinforcement Learning & Time Series Experiments

This repository contains two advanced deep learning projects exploring different domains of machine learning.
A collection of machine learning experiments and exploratory projects. Hands-on experiments focused on learning rather than perfection.

## Structure

- **rl-ppo-pacman-custom-reward/**  
  **Reinforcement Learning** implementation using **PPO** algorithm from Stable-Baselines3 to train an agent playing Ms. Pac-Man. Features a sophisticated **custom reward function** that provides intelligent incentives for:
  - Ghost avoidance behavior
  - Exploration encouragement  
  - Strategic scoring optimization

- **time-series-lstm-attention-pm25/**  
  **Time Series Forecasting** of Beijing PM2.5 air pollution data using **LSTM networks with custom Attention Mechanism**. Includes:
  - Feature engineering for temporal patterns
  - Attention weight visualization for model interpretability
  - Advanced preprocessing with time-based features

## Requirements

Core dependencies for both projects:
- Python 3.8+
- TensorFlow 2.15.0
- Stable-Baselines3 2.0.0
- Gymnasium 0.29.1
- Pandas 2.1.4
- NumPy 1.24.3
- Matplotlib 3.8.2
- Scikit-learn 1.3.2

## Technical Highlights

### Reinforcement Learning Project
- Custom reward wrapper for behavior shaping
- Frame stacking for temporal processing
- PPO algorithm with CNN feature extraction
- Integration with Atari Learning Environment

### Time Series Project
- Custom self-attention layer implementation
- Multi-feature temporal analysis
- Advanced feature engineering (dew point difference, rolling means)
- Attention weight visualization for model interpretability