"""Lab 05 参考答案：CartPole-v1 极简 PPO-Clip + Pendulum-v1 打靶法 MPC。"""
from pathlib import Path
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.rl_utils import set_seed, get_device, moving_average, configure_matplotlib, save_lab_figure


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        logits = self.actor(x)
        value = self.critic(x)
        return logits, value


class PPOAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        actor_lr: float = 1e-3,
        critic_lr: float = 1e-2,
        gamma: float = 0.98,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        epochs: int = 10,
        device=None,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.device = device or get_device()
        self.net = ActorCritic(state_dim, action_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.net.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.net.critic.parameters(), lr=critic_lr)

    def select_action(self, state, greedy: bool = False):
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.net(s)
            if greedy:
                return int(logits.argmax(dim=1).item()), 0.0
            dist = Categorical(logits=logits)
            action = dist.sample()
            return int(action.item()), float(dist.log_prob(action).item())

    def compute_gae(self, rewards, values, next_values, dones):
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * next_values[t] * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def update(self, traj):
        states = torch.as_tensor(np.asarray(traj["states"], dtype=np.float32), device=self.device)
        actions = torch.as_tensor(np.asarray(traj["actions"], dtype=np.int64), device=self.device)
        old_log_probs = torch.as_tensor(np.asarray(traj["log_probs"], dtype=np.float32), device=self.device)
        rewards = np.asarray(traj["rewards"], dtype=np.float32)
        next_states = torch.as_tensor(np.asarray(traj["next_states"], dtype=np.float32), device=self.device)
        dones = np.asarray(traj["dones"], dtype=np.float32)

        with torch.no_grad():
            _, values = self.net(states)
            _, next_values = self.net(next_states)
        values_np = values.squeeze(1).cpu().numpy()
        next_values_np = next_values.squeeze(1).cpu().numpy()

        advantages_np, returns_np = self.compute_gae(rewards, values_np, next_values_np, dones)
        advantages = torch.as_tensor(advantages_np, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = torch.as_tensor(returns_np, device=self.device)

        # PPO-Clip 多轮更新
        for _ in range(self.epochs):
            logits, cur_values = self.net(states)
            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(actions)
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(cur_values.squeeze(1), returns)

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()


def train_ppo_cartpole(episodes: int = 250, seed: int = 42):
    set_seed(seed)
    env = gym.make("CartPole-v1")
    agent = PPOAgent(env.observation_space.shape[0], env.action_space.n)
    returns = []

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        traj = {"states": [], "actions": [], "log_probs": [], "rewards": [], "next_states": [], "dones": []}
        done = False
        while not done:
            action, log_prob = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            traj["states"].append(state)
            traj["actions"].append(action)
            traj["log_probs"].append(log_prob)
            traj["rewards"].append(reward)
            traj["next_states"].append(next_state)
            traj["dones"].append(float(terminated))
            state = next_state
        agent.update(traj)
        returns.append(float(sum(traj["rewards"])))

    eval_scores = []
    for ep in range(10):
        state, _ = env.reset(seed=8000 + ep)
        score, done = 0.0, False
        while not done:
            action, _ = agent.select_action(state, greedy=True)
            state, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            score += r
        eval_scores.append(score)
    env.close()
    return np.array(returns), float(np.mean(eval_scores))


# ================= Part 2: Pendulum-v1 打靶法 MPC =================

def angle_normalize(x):
    return ((x + np.pi) % (2.0 * np.pi)) - np.pi


def pendulum_dynamics_batch(theta, thdot, action):
    """Pendulum-v1 向量化单步物理预测模型（返回 next_theta, next_thdot, reward）。"""
    g, m, l, dt = 10.0, 1.0, 1.0, 0.05
    u = np.clip(action, -2.0, 2.0)
    costs = angle_normalize(theta) ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)
    new_thdot = np.clip(
        thdot + (3.0 * g / (2.0 * l) * np.sin(theta) + 3.0 / (m * l ** 2) * u) * dt,
        -8.0,
        8.0,
    )
    new_theta = theta + new_thdot * dt
    return new_theta, new_thdot, -costs


def random_shooting_mpc(theta0: float, thdot0: float, num_samples: int = 500, horizon: int = 15) -> float:
    """随机打靶法（Random Shooting MPC）：并行推演 K 条 H 步动作序列，返回最优首动作。"""
    actions = np.random.uniform(-2.0, 2.0, size=(num_samples, horizon))
    theta = np.full(num_samples, theta0, dtype=np.float64)
    thdot = np.full(num_samples, thdot0, dtype=np.float64)
    total_rewards = np.zeros(num_samples, dtype=np.float64)

    for h in range(horizon):
        theta, thdot, r = pendulum_dynamics_batch(theta, thdot, actions[:, h])
        total_rewards += r

    best_idx = int(np.argmax(total_rewards))
    return float(actions[best_idx, 0])


def run_mpc_pendulum(seed: int = 42):
    set_seed(seed)
    env = gym.make("Pendulum-v1")
    obs, _ = env.reset(seed=seed)
    angles, rewards = [], []
    done = False
    while not done:
        theta = float(np.arctan2(obs[1], obs[0]))
        thdot = float(obs[2])
        angles.append(angle_normalize(theta))
        u = random_shooting_mpc(theta, thdot, num_samples=500, horizon=15)
        obs, r, terminated, truncated, _ = env.step(np.array([u], dtype=np.float32))
        rewards.append(float(r))
        done = terminated or truncated
    env.close()
    return np.array(angles), float(sum(rewards))


def main(student_id="00000000", student_name="Solution"):
    t0 = time.time()
    configure_matplotlib()
    ppo_returns, ppo_eval = train_ppo_cartpole(episodes=250, seed=42)
    t_ppo = time.time() - t0

    t1 = time.time()
    mpc_angles, mpc_return = run_mpc_pendulum(seed=42)
    t_mpc = time.time() - t1

    print(f"PPO (CartPole): eval={ppo_eval:.1f} in {t_ppo:.1f}s | MPC (Pendulum): return={mpc_return:.1f} in {t_mpc:.1f}s")
    assert ppo_eval >= 400, f"PPO eval too low: {ppo_eval}"
    assert mpc_return > -300, f"MPC return too low: {mpc_return}"
    print("[PASS] Lab 05 验收指标已达标！")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(moving_average(ppo_returns, 15), linewidth=2, color="#1f77b4", label=f"PPO-Clip (eval={ppo_eval:.0f})")
    axes[0].axhline(400, color="gray", linestyle="--", alpha=0.7, label="Pass Threshold (400)")
    axes[0].set_title("Part 1: PPO-Clip on CartPole-v1")
    axes[0].set_xlabel("Episodes")
    axes[0].set_ylabel("Smoothed Return")
    axes[0].legend()

    axes[1].plot(mpc_angles, linewidth=2, color="#2ca02c", label=f"MPC Angle (return={mpc_return:.1f})")
    axes[1].axhline(0.0, color="gray", linestyle="--", alpha=0.7, label="Upright Target (0 rad)")
    axes[1].set_title("Part 2: Random Shooting MPC on Pendulum-v1")
    axes[1].set_xlabel("Time Steps")
    axes[1].set_ylabel("Pendulum Angle (rad)")
    axes[1].legend()

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    summary = f"PPO_eval={ppo_eval:.0f} ({t_ppo:.1f}s), MPC_ret={mpc_return:.1f} ({t_mpc:.1f}s)"
    save_lab_figure(fig, "Lab05", student_id, student_name, summary)
    plt.close(fig)


if __name__ == "__main__":
    main()
