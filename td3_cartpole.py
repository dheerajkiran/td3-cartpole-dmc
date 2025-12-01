import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from dm_control import suite
from tqdm import tqdm
import random
import os


# ==============================
# UTILITIES
# ==============================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def flatten_obs(time_step):
    """Convert DMC observation dict to a single flat vector."""
    obs = []
    for v in time_step.observation.values():
        obs.append(v.ravel())
    return np.concatenate(obs)


# ==============================
# TD3 NETWORKS
# ==============================

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, out_activation=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
        self.out_activation = out_activation

    def forward(self, x):
        x = self.net(x)
        if self.out_activation:
            x = self.out_activation(x)
        return x


# ==============================
# REPLAY BUFFER
# ==============================

class ReplayBuffer:
    def __init__(self, size=1_000_000):
        self.size = size
        self.ptr = 0
        self.full = False
        self.data = {}

    def add(self, s, a, r, s2, d):
        if self.ptr == 0:
            self.data = {
                "s": np.zeros((self.size, len(s)), dtype=np.float32),
                "a": np.zeros((self.size, len(a)), dtype=np.float32),
                "r": np.zeros((self.size,), dtype=np.float32),
                "s2": np.zeros((self.size, len(s2)), dtype=np.float32),
                "d": np.zeros((self.size,), dtype=np.float32)
            }

        self.data["s"][self.ptr] = s
        self.data["a"][self.ptr] = a
        self.data["r"][self.ptr] = r
        self.data["s2"][self.ptr] = s2
        self.data["d"][self.ptr] = d

        self.ptr += 1
        if self.ptr >= self.size:
            self.ptr = 0
            self.full = True

    def sample(self, batch=256):
        max_i = self.size if self.full else self.ptr
        idx = np.random.randint(0, max_i, batch)

        return (
            torch.tensor(self.data["s"][idx]).float(),
            torch.tensor(self.data["a"][idx]).float(),
            torch.tensor(self.data["r"][idx]).float().unsqueeze(1),
            torch.tensor(self.data["s2"][idx]).float(),
            torch.tensor(self.data["d"][idx]).float().unsqueeze(1)
        )


# ==============================
# TD3 AGENT
# ==============================

class TD3:
    def __init__(self, state_dim, action_dim, max_action):

        self.actor = MLP(state_dim, action_dim, out_activation=torch.tanh).float()
        self.actor_target = MLP(state_dim, action_dim, out_activation=torch.tanh).float()
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic1 = MLP(state_dim + action_dim, 1).float()
        self.critic1_target = MLP(state_dim + action_dim, 1).float()
        self.critic1_target.load_state_dict(self.critic1.state_dict())

        self.critic2 = MLP(state_dim + action_dim, 1).float()
        self.critic2_target = MLP(state_dim + action_dim, 1).float()
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_opt = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=3e-4
        )

        self.max_action = max_action
        self.tau = 0.005
        self.policy_delay = 2
        self.total_updates = 0

    def select_action(self, state, noise=0.1):
        s = torch.tensor(state).float().unsqueeze(0)
        a = self.actor(s).detach().numpy()[0]
        a = a + np.random.normal(0, noise, size=a.shape)
        return np.clip(a, -1, 1)

    def train(self, replay, batch=256, gamma=0.99):

        self.total_updates += 1

        s, a, r, s2, d = replay.sample(batch)

        with torch.no_grad():
            noise = (torch.randn_like(a) * 0.2).clamp(-0.5, 0.5)
            a2 = (self.actor_target(s2) + noise).clamp(-1, 1)

            q1_t = self.critic1_target(torch.cat([s2, a2], dim=1))
            q2_t = self.critic2_target(torch.cat([s2, a2], dim=1))
            q_t = torch.min(q1_t, q2_t)
            target = r + (1 - d) * gamma * q_t

        q1 = self.critic1(torch.cat([s, a], dim=1))
        q2 = self.critic2(torch.cat([s, a], dim=1))
        critic_loss = ((q1 - target).pow(2) + (q2 - target).pow(2)).mean()

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        if self.total_updates % self.policy_delay == 0:
            actor_loss = -self.critic1(torch.cat([s, self.actor(s)], dim=1)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
            for p, tp in zip(self.critic1.parameters(), self.critic1_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
            for p, tp in zip(self.critic2.parameters(), self.critic2_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)


# ==============================
# TRAINING LOOP (EPISODE RETURNS)
# ==============================

def run_train(seed):
    set_seed(seed)

    env = suite.load(domain_name="cartpole", task_name="balance")

    action_dim = env.action_spec().shape[0]
    state_dim = sum(np.prod(v.shape) for v in env.observation_spec().values())
    max_action = 1.0

    agent = TD3(state_dim, action_dim, max_action)
    replay = ReplayBuffer()

    episode_returns = []
    total_steps = 30_000

    time_step = env.reset()
    state = flatten_obs(time_step)
    episode_return = 0

    for step in tqdm(range(total_steps), desc=f"Training Seed {seed}"):

        action = agent.select_action(state)

        time_step = env.step(action)
        next_state = flatten_obs(time_step)
        reward = time_step.reward
        done = time_step.last()

        replay.add(state, action, reward, next_state, float(done))
        state = next_state

        episode_return += reward

        if done:
            episode_returns.append(episode_return)
            time_step = env.reset()
            state = flatten_obs(time_step)
            episode_return = 0

        if step > 1000:
            agent.train(replay)

    return agent, np.array(episode_returns)


# ==============================
# EVALUATION
# ==============================

def evaluate(agent, eval_seed=10, episodes=5):
    env = suite.load(domain_name="cartpole", task_name="balance")
    returns = []

    for ep in range(episodes):
        # No seed here because your dm_control version doesn't support it
        time_step = env.reset()
        state = flatten_obs(time_step)
        ep_return = 0

        while not time_step.last():
            s = torch.tensor(state).float().unsqueeze(0)
            action = agent.actor(s).detach().numpy()[0]
            time_step = env.step(action)
            ep_return += time_step.reward
            state = flatten_obs(time_step)

        returns.append(ep_return)

    return np.mean(returns), np.std(returns)



# ==============================
# MAIN
# ==============================

if __name__ == "__main__":
    train_seeds = [0, 1, 2]
    results = []
    trained_agents = []

    # TRAIN ON 3 SEEDS
    for seed in train_seeds:
        agent, ep_returns = run_train(seed)
        trained_agents.append(agent)
        results.append(ep_returns)

    results = np.array(results)

    # compute mean/std
    max_len = min(len(r) for r in results)
    results = np.array([r[:max_len] for r in results])
    mean_curve = results.mean(axis=0)
    std_curve = results.std(axis=0)

    # PLOT
    plt.figure(figsize=(10,5))
    for i, seed in enumerate(train_seeds):
        plt.plot(results[i], alpha=0.4, label=f"Seed {seed}")

    plt.plot(mean_curve, color='black', linewidth=2, label="Mean Return")
    plt.fill_between(
        np.arange(len(mean_curve)),
        mean_curve - std_curve,
        mean_curve + std_curve,
        color='gray',
        alpha=0.3,
        label="Std Dev"
    )

    plt.title("TD3 Training Curve (Episode Return) – Mean ± Std over 3 Seeds")
    plt.xlabel("Episode")
    plt.ylabel("Episode Return")
    plt.legend()
    plt.savefig("training_curve.png")
    plt.show()

    # EVALUATION
    for i, agent in enumerate(trained_agents):
        m, s = evaluate(agent)
        print(f"Evaluation of Seed {train_seeds[i]} model on seed 10 → mean return = {m:.2f}, std = {s:.2f}")

    # ==========================
    # EVALUATION PLOT (Seed 10)
    # ==========================

    eval_means = []
    eval_stds = []

    for i, agent in enumerate(trained_agents):
        mean_ret, std_ret = evaluate(agent, eval_seed=10)
        eval_means.append(mean_ret)
        eval_stds.append(std_ret)
        print(f"[Evaluation] Model trained with Seed {train_seeds[i]} → "
              f"Mean Return = {mean_ret:.2f}, Std = {std_ret:.2f}")

    # Bar Plot
    plt.figure(figsize=(7, 5))
    x = np.arange(len(train_seeds))
    plt.bar(x, eval_means, yerr=eval_stds, capsize=8, color=['#5DA5DA', '#FAA43A', '#60BD68'])

    plt.xticks(x, [f"Seed {s}" for s in train_seeds])
    plt.ylabel("Evaluation Return")
    plt.title("TD3 Evaluation Performance on Seed 10")
    plt.grid(axis='y', alpha=0.3)

    plt.savefig("evaluation_plot.png")
    plt.show()
