import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions as D
import numpy as np
import random

# Try to import gymnasium first (preferred), fall back to gym
try:
    import gymnasium as gym
    GYM_VERSION = "gymnasium"
except ImportError:
    try:
        import gym
        GYM_VERSION = "gym"
    except ImportError:
        raise ImportError("Neither gymnasium nor gym is installed. Please install one of them.")


def reset_env(env):
    result = env.reset()
    if isinstance(result, tuple):
        obs, info = result
        return obs, info
    else:
        return result, {}


def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        done = terminated or truncated
        return obs, reward, done, terminated, truncated, info
    elif len(result) == 4:
        obs, reward, done, info = result
        terminated = done
        truncated = False
        return obs, reward, done, terminated, truncated, info
    else:
        obs, reward, done = result
        terminated = done
        truncated = False
        info = {}
        return obs, reward, done, terminated, truncated, info


class ActorCritic(nn.Module):
    """Actor-Critic network with separate heads for policy and value."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        # Separate networks for actor and critic (often works better than shared)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        
        # Orthogonal initialization
        self._init_weights()
    
    def _init_weights(self):
        for module in [self.actor, self.critic]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.constant_(layer.bias, 0.0)
        # Smaller init for policy output
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
    
    def get_value(self, x):
        return self.critic(x).squeeze(-1)
    
    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        dist = D.Categorical(logits=logits)
        
        if action is None:
            action = dist.sample()
        
        return action, dist.log_prob(action), dist.entropy(), self.critic(x).squeeze(-1)


def compute_gae(rewards, values, dones, gamma, gae_lambda):
    """
    Compute Generalized Advantage Estimation (GAE).
    This provides lower variance advantage estimates than simple returns - baseline.
    """
    advantages = []
    gae = 0
    
    # Add bootstrap value (0 for terminal states)
    next_value = 0
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_val = next_value
        else:
            next_val = values[t + 1]
        
        # TD error: δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
        delta = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
        
        # GAE: A_t = δ_t + γλ * A_{t+1}
        gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    
    return advantages


def train_ppo(
    env_name="CartPole-v1",
    max_episodes=500,
    gamma=0.99,
    gae_lambda=0.95,
    learning_rate=3e-4,
    clip_epsilon=0.2,
    entropy_coef=0.01,
    value_coef=0.5,
    max_grad_norm=0.5,
    update_epochs=4,
    minibatch_size=64,
    device=None
):
    """
    Train using PPO (Proximal Policy Optimization).
    
    Key improvements over vanilla A2C:
    - Clipped surrogate objective prevents too large policy updates
    - Multiple epochs of updates per batch of data (sample efficient)
    - GAE for better advantage estimation
    """
    # Env setup
    env = gym.make(env_name)
    
    # Seeding
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        env.reset(seed=seed)
    except TypeError:
        env.seed(seed)

    # Device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Using {GYM_VERSION} for environment")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    print(f"State dim: {state_dim}, Action dim: {action_dim}")

    model = ActorCritic(state_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, eps=1e-5)

    episode_rewards = []
    global_step = 0

    for episode in range(max_episodes):
        # Collect episode data
        states = []
        actions = []
        rewards = []
        dones = []
        log_probs = []
        values = []
        
        state, _ = reset_env(env)
        done = False
        episode_reward = 0.0

        while not done:
            state_t = torch.tensor(state, dtype=torch.float32, device=device)
            
            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(state_t)
            
            next_state, reward, done, _, _, _ = step_env(env, action.item())
            
            states.append(state)
            actions.append(action.item())
            rewards.append(reward)
            dones.append(float(done))
            log_probs.append(log_prob.item())
            values.append(value.item())
            
            episode_reward += reward
            state = next_state
            global_step += 1

        episode_rewards.append(episode_reward)

        # Compute advantages using GAE
        advantages = compute_gae(rewards, values, dones, gamma, gae_lambda)
        returns = [adv + val for adv, val in zip(advantages, values)]

        # Convert to tensors
        states_t = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=device)
        old_log_probs_t = torch.tensor(log_probs, dtype=torch.float32, device=device)
        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=device)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # PPO update: multiple epochs over the collected data
        batch_size = len(states)
        
        for _ in range(update_epochs):
            # Shuffle indices for minibatches
            indices = np.random.permutation(batch_size)
            
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_indices = indices[start:end]
                
                mb_states = states_t[mb_indices]
                mb_actions = actions_t[mb_indices]
                mb_old_log_probs = old_log_probs_t[mb_indices]
                mb_advantages = advantages_t[mb_indices]
                mb_returns = returns_t[mb_indices]

                # Get current policy outputs
                _, new_log_probs, entropy, new_values = model.get_action_and_value(
                    mb_states, mb_actions
                )

                # Policy loss with clipping
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (clipped)
                value_loss = ((new_values - mb_returns) ** 2).mean()

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        # Logging
        avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)

        if (episode + 1) % 10 == 0 or episode == 0:
            print(f"Episode {episode+1:4d} | Reward: {episode_reward:6.1f} | "
                  f"Avg (100): {avg_reward:6.1f} | Steps: {global_step:6d}")

        # Early stop if solved
        if len(episode_rewards) >= 100 and avg_reward >= 195.0:
            print(f"\n🎉 Solved in {episode+1} episodes! Avg reward (last 100): {avg_reward:.2f}")
            break

    env.close()
    return model, episode_rewards


if __name__ == "__main__":
    print("=" * 60)
    print("Training PPO on CartPole-v1")
    print("=" * 60)
    
    model, rewards = train_ppo(
        env_name="CartPole-v1",
        max_episodes=500,
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=3e-4,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        update_epochs=4,
        minibatch_size=64,
    )
    
    print(f"\nTraining complete! Final avg reward: {np.mean(rewards[-100:]):.2f}")
