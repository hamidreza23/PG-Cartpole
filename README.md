# Policy Gradient Methods for CartPole

A clean implementation of **PPO (Proximal Policy Optimization)** to solve the CartPole-v1 environment from OpenAI Gymnasium.

<p align="center">
  <img src="https://gymnasium.farama.org/_images/cart_pole.gif" alt="CartPole" width="400">
</p>

## Overview

This repository demonstrates policy gradient reinforcement learning, progressing from vanilla REINFORCE to PPO. The final PPO implementation reliably solves CartPole in ~200-300 episodes.

### Algorithm: PPO (Proximal Policy Optimization)

PPO is a state-of-the-art policy gradient method that improves training stability through:

- **Clipped Surrogate Objective** - Prevents destructively large policy updates
- **Generalized Advantage Estimation (GAE)** - Lower variance advantage estimates
- **Multiple Update Epochs** - Reuses collected data for sample efficiency
- **Separate Actor-Critic Networks** - Independent policy and value function learning

#### The PPO Objective

```
L_CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]

where r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
```

## Installation

```bash
git clone https://github.com/hamidreza23/PG-Cartpole.git
cd PG-Cartpole
pip install -r requirements.txt
```

## Usage

```bash
python pg_cartpole.py
```

### Expected Output

```
============================================================
Training PPO on CartPole-v1
============================================================
Using device: cpu
Using gymnasium for environment
State dim: 4, Action dim: 2
Episode    1 | Reward:   18.0 | Avg (100):   18.0 | Steps:     18
Episode   10 | Reward:   45.0 | Avg (100):   32.5 | Steps:    325
...
Episode  250 | Reward:  500.0 | Avg (100):  198.5 | Steps:  52000

🎉 Solved in 250 episodes! Avg reward (last 100): 198.50
```

## Architecture

```
ActorCritic Network:
├── Actor (Policy)
│   ├── Linear(4 → 64) + Tanh
│   ├── Linear(64 → 64) + Tanh
│   └── Linear(64 → 2)  → action logits
│
└── Critic (Value Function)
    ├── Linear(4 → 64) + Tanh
    ├── Linear(64 → 64) + Tanh
    └── Linear(64 → 1)  → state value V(s)
```

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `learning_rate` | 3e-4 | Adam optimizer learning rate |
| `gamma` | 0.99 | Discount factor |
| `gae_lambda` | 0.95 | GAE lambda for advantage estimation |
| `clip_epsilon` | 0.2 | PPO clipping parameter |
| `entropy_coef` | 0.01 | Entropy bonus coefficient |
| `value_coef` | 0.5 | Value loss coefficient |
| `update_epochs` | 4 | PPO epochs per episode |
| `minibatch_size` | 64 | Minibatch size for updates |

## Requirements

- Python 3.8+
- PyTorch >= 2.0.0
- NumPy >= 1.24.0
- Gymnasium >= 0.29.0

## References

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (Schulman et al., 2017)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (Schulman et al., 2015)
- [OpenAI Spinning Up - PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

## License

MIT

