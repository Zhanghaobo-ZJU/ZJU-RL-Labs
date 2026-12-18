"""Lab 04 参考答案：CartPole-v1 上的 DQN 与 Double DQN。"""
from collections import deque
from pathlib import Path
import random
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.rl_utils import set_seed, get_device, moving_average, configure_matplotlib, save_lab_figure


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def add(self, s, a, r, s_next, done):
        self.buffer.append((s, a, r, s_next, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, done = zip(*batch)
        return (
            np.asarray(s, dtype=np.float32),
            np.asarray(a, dtype=np.int64),
            np.asarray(r, dtype=np.float32),
            np.asarray(s_next, dtype=np.float32),
            np.asarray(done, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class QNet(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.98,
        target_update: int = 15,
        double_dqn: bool = False,
        device=None,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.target_update = target_update
        self.double_dqn = double_dqn
        self.device = device or get_device()

        self.q_net = QNet(state_dim, action_dim).to(self.device)
        self.target_q_net = QNet(state_dim, action_dim).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.step_count = 0

    def select_action(self, state, epsilon: float = 0.0) -> int:
        if np.random.random() < epsilon:
            return int(np.random.randint(self.action_dim))
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.q_net(s).argmax(dim=1).item())

    def update(self, batch):
        states, actions, rewards, next_states, dones = batch
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device).unsqueeze(1)

        # 1. 计算当前网络 Q(s, a)
        q_values = self.q_net(states).gather(1, actions)

        # 2. 计算 TD Target（DQN vs Double DQN）
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
                max_next_q = self.target_q_net(next_states).gather(1, next_actions)
            else:
                max_next_q = self.target_q_net(next_states).max(dim=1, keepdim=True)[0]
            td_targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        # 3. 反向传播更新
        loss = F.mse_loss(q_values, td_targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        # 4. 定期同步目标网络
        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())

        return float(q_values.mean().item())


def train_dqn(double_dqn: bool = False, episodes: int = 240, seed: int = 42):
    set_seed(seed)
    env = gym.make("CartPole-v1")
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        double_dqn=double_dqn,
    )
    buffer = ReplayBuffer(capacity=10000)
    batch_size = 64
    returns, mean_qs = [], []
    total_steps = 0

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        eps = max(0.05, 0.3 * (0.985 ** ep))
        ep_ret = 0.0
        ep_qs = []
        done = False
        while not done:
            action = agent.select_action(state, epsilon=eps)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buffer.add(state, action, reward, next_state, float(terminated))
            state = next_state
            ep_ret += reward
            total_steps += 1
            if len(buffer) >= 200 and total_steps % 2 == 0:
                ep_qs.append(agent.update(buffer.sample(batch_size)))
        returns.append(ep_ret)
        mean_qs.append(float(np.mean(ep_qs)) if ep_qs else 0.0)
        if len(returns) >= 15 and np.mean(returns[-15:]) >= 475:
            break

    # 贪心评估 10 回合
    eval_scores = []
    for ep in range(10):
        state, _ = env.reset(seed=9000 + ep)
        score, done = 0.0, False
        while not done:
            action = agent.select_action(state, epsilon=0.0)
            state, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            score += r
        eval_scores.append(score)
    env.close()
    return np.array(returns), np.array(mean_qs), float(np.mean(eval_scores))


def main(student_id="00000000", student_name="Solution"):
    t0 = time.time()
    configure_matplotlib()
    dqn_ret, dqn_q, dqn_eval = train_dqn(double_dqn=False, episodes=240, seed=42)
    ddqn_ret, ddqn_q, ddqn_eval = train_dqn(double_dqn=True, episodes=240, seed=42)
    elapsed = time.time() - t0
    print(f"Elapsed: {elapsed:.1f}s | DQN Eval: {dqn_eval:.1f} | Double DQN Eval: {ddqn_eval:.1f}")
    assert dqn_eval >= 400 and ddqn_eval >= 400, f"Eval too low: DQN={dqn_eval}, DDQN={ddqn_eval}"
    print("[PASS] Lab 04 验收指标已达标！")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(moving_average(dqn_ret, 15), label=f"DQN (eval={dqn_eval:.0f})", linewidth=2)
    axes[0].plot(moving_average(ddqn_ret, 15), label=f"Double DQN (eval={ddqn_eval:.0f})", linewidth=2)
    axes[0].axhline(400, color="gray", linestyle="--", alpha=0.7, label="Pass Threshold (400)")
    axes[0].set_title("CartPole-v1 Training Return")
    axes[0].set_xlabel("Episodes")
    axes[0].set_ylabel("Smoothed Return")
    axes[0].legend()

    axes[1].plot(moving_average(dqn_q, 15), label="DQN Mean Q", linewidth=2)
    axes[1].plot(moving_average(ddqn_q, 15), label="Double DQN Mean Q", linewidth=2)
    axes[1].set_title("Estimated Q-Value Over Training")
    axes[1].set_xlabel("Episodes")
    axes[1].set_ylabel("Mean Q(s, a)")
    axes[1].legend()

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    summary = f"DQN_eval={dqn_eval:.0f}, DDQN_eval={ddqn_eval:.0f}, time={elapsed:.1f}s"
    save_lab_figure(fig, "Lab04", student_id, student_name, summary)
    plt.close(fig)


if __name__ == "__main__":
    main()
