"""Lab 07 参考答案：2D 稀疏奖励寻点任务中的 DQN 与 HER（事后经验回放）。"""
from collections import deque
from pathlib import Path
import random
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.rl_utils import set_seed, get_device, moving_average, configure_matplotlib, save_lab_figure


class Point2DEnv:
    """极简 2D 平面目标导向寻点环境（复现第 13 讲第 7 页稀疏奖励设定）。"""

    def __init__(self, size: float = 12.0, step_size: float = 0.6, goal_radius: float = 0.45, max_steps: int = 40):
        self.size = size
        self.step_size = step_size
        self.goal_radius = goal_radius
        self.max_steps = max_steps
        self.action_deltas = np.array(
            [[-step_size, 0.0], [step_size, 0.0], [0.0, -step_size], [0.0, step_size]],
            dtype=np.float32,
        )
        self.pos = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)
        self.steps = 0

    def reset(self, rng=None):
        rng = rng or np.random
        self.pos = rng.uniform(0.5, self.size - 0.5, size=2).astype(np.float32)
        while True:
            self.goal = rng.uniform(0.5, self.size - 0.5, size=2).astype(np.float32)
            if np.linalg.norm(self.goal - self.pos) >= 5.5:
                break
        self.steps = 0
        return self.pos.copy(), self.goal.copy()

    def compute_reward(self, achieved_pos, goal):
        """稀疏奖励：到达目标半径内返回 0，否则返回 -1。"""
        dist = float(np.linalg.norm(achieved_pos - goal))
        reached = dist <= self.goal_radius
        return (0.0 if reached else -1.0), reached

    def step(self, action: int):
        self.pos = np.clip(self.pos + self.action_deltas[action], 0.0, self.size)
        self.steps += 1
        reward, reached = self.compute_reward(self.pos, self.goal)
        done = reached or (self.steps >= self.max_steps)
        return self.pos.copy(), reward, reached, done


def make_obs(pos, goal, size: float = 12.0) -> np.ndarray:
    """将当前位置与目标拼接并归一化为 4 维状态输入 [x, y, gx, gy]。"""
    return np.concatenate([pos, goal], axis=0).astype(np.float32) / size


class GoalQNet(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, x):
        return self.net(x)


def store_episode_with_her(buffer, episode_transitions, goal, env: Point2DEnv, use_her: bool = True, k_future: int = 4):
    """将整条轨迹写入经验池；若启用 HER，额外使用未来实际到达的位置作为虚拟目标重标。"""
    T = len(episode_transitions)
    for t in range(T):
        pos, action, next_pos = episode_transitions[t]
        # 1. 写入原始目标的真实转移
        r, reached = env.compute_reward(next_pos, goal)
        buffer.append((make_obs(pos, goal), action, r, make_obs(next_pos, goal), float(reached)))

        # 2. HER: 从同一轨迹的未来步 [t, T-1] 中采样 k_future 个虚拟目标 g'
        if use_her:
            future_indices = np.random.randint(t, T, size=k_future)
            for fut_idx in future_indices:
                new_goal = episode_transitions[fut_idx][2]
                new_r, new_reached = env.compute_reward(next_pos, new_goal)
                buffer.append((
                    make_obs(pos, new_goal),
                    action,
                    new_r,
                    make_obs(next_pos, new_goal),
                    float(new_reached),
                ))


def train_goal_dqn(use_her: bool = True, episodes: int = 320, seed: int = 42):
    set_seed(seed)
    device = get_device()
    env = Point2DEnv()
    q_net = GoalQNet().to(device)
    target_net = GoalQNet().to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=2e-3)
    buffer = deque(maxlen=40000)

    gamma = 0.95
    batch_size = 128
    success_history = []
    grad_steps = 0

    for ep in range(episodes):
        pos, goal = env.reset()
        eps = max(0.05, 0.4 * (0.99 ** ep))
        episode_transitions = []
        ep_success = 0.0

        for _ in range(env.max_steps):
            if np.random.random() < eps:
                action = int(np.random.randint(4))
            else:
                with torch.no_grad():
                    x = torch.as_tensor(make_obs(pos, goal), device=device).unsqueeze(0)
                    action = int(q_net(x).argmax(dim=1).item())
            next_pos, _, reached, done = env.step(action)
            episode_transitions.append((pos, action, next_pos))
            pos = next_pos
            if reached:
                ep_success = 1.0
            if done:
                break

        success_history.append(ep_success)
        store_episode_with_her(buffer, episode_transitions, goal, env, use_her=use_her, k_future=4)

        if len(buffer) >= batch_size:
            for _ in range(15):
                batch = random.sample(buffer, batch_size)
                s, a, r, ns, d = zip(*batch)
                s_t = torch.as_tensor(np.asarray(s, dtype=np.float32), device=device)
                a_t = torch.as_tensor(np.asarray(a, dtype=np.int64), device=device).unsqueeze(1)
                r_t = torch.as_tensor(np.asarray(r, dtype=np.float32), device=device).unsqueeze(1)
                ns_t = torch.as_tensor(np.asarray(ns, dtype=np.float32), device=device)
                d_t = torch.as_tensor(np.asarray(d, dtype=np.float32), device=device).unsqueeze(1)

                q_val = q_net(s_t).gather(1, a_t)
                with torch.no_grad():
                    next_a = q_net(ns_t).argmax(dim=1, keepdim=True)
                    next_q = target_net(ns_t).gather(1, next_a)
                    target = r_t + gamma * next_q * (1.0 - d_t)

                loss = F.mse_loss(q_val, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                grad_steps += 1
                if grad_steps % 40 == 0:
                    target_net.load_state_dict(q_net.state_dict())

    # 测试 40 个随机新目标并记录前 4 条轨迹用于画图
    rng = np.random.default_rng(999)
    eval_success = 0
    sample_trajs = []
    for i in range(40):
        pos, goal = env.reset(rng=rng)
        path = [pos.copy()]
        reached_flag = False
        for _ in range(env.max_steps):
            with torch.no_grad():
                x = torch.as_tensor(make_obs(pos, goal), device=device).unsqueeze(0)
                action = int(q_net(x).argmax(dim=1).item())
            pos, _, reached, done = env.step(action)
            path.append(pos.copy())
            if reached:
                reached_flag = True
                break
            if done:
                break
        eval_success += int(reached_flag)
        if i < 4:
            sample_trajs.append((np.array(path), goal.copy(), reached_flag))

    return np.array(success_history), eval_success / 40.0, sample_trajs


def main(student_id="00000000", student_name="Solution"):
    t0 = time.time()
    configure_matplotlib()
    no_her_hist, no_her_rate, _ = train_goal_dqn(use_her=False, episodes=320, seed=42)
    her_hist, her_rate, sample_trajs = train_goal_dqn(use_her=True, episodes=320, seed=42)
    elapsed = time.time() - t0

    print(f"Elapsed: {elapsed:.1f}s | Eval Success -> DQN only: {no_her_rate*100:.1f}% | DQN + HER: {her_rate*100:.1f}%")
    assert her_rate >= 0.85 and her_rate > no_her_rate + 0.3
    print("[PASS] Lab 07 验收指标已达标！")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].plot(moving_average(no_her_hist, 25) * 100, linewidth=2, label=f"DQN only (eval={no_her_rate*100:.0f}%)")
    axes[0].plot(moving_average(her_hist, 25) * 100, linewidth=2, label=f"DQN + HER (eval={her_rate*100:.0f}%)")
    axes[0].axhline(85, color="gray", linestyle="--", alpha=0.7, label="Pass Threshold (85%)")
    axes[0].set_ylim(-5, 108)
    axes[0].set_title("2D Sparse-Reward Goal Reaching Success Rate")
    axes[0].set_xlabel("Episodes")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].legend()

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for idx, (path, goal, ok) in enumerate(sample_trajs):
        c = colors[idx % len(colors)]
        axes[1].plot(path[:, 0], path[:, 1], "-o", markersize=3.5, linewidth=2, color=c, label=f"Goal {idx+1} ({'OK' if ok else 'Fail'})")
        axes[1].scatter(path[0, 0], path[0, 1], marker="s", s=55, color=c)
        axes[1].scatter(goal[0], goal[1], marker="*", s=160, color=c, edgecolor="black")
    axes[1].set_xlim(0, 12)
    axes[1].set_ylim(0, 12)
    axes[1].set_aspect("equal")
    axes[1].set_title("DQN + HER Test Trajectories (Square=Start, Star=Goal)")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")
    axes[1].legend(loc="best", fontsize=8.5)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    summary = f"NoHER={no_her_rate*100:.0f}%, HER={her_rate*100:.0f}%, time={elapsed:.1f}s"
    save_lab_figure(fig, "Lab07", student_id, student_name, summary)
    plt.close(fig)


if __name__ == "__main__":
    main()
