"""Lab 06 参考答案：行为克隆（BC）与离线保守 Q 学习（CQL）。"""
from pathlib import Path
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
from utils.rl_utils import set_seed, get_device, configure_matplotlib, save_lab_figure


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def evaluate_policy_net(net, n_episodes: int = 15, device=None) -> float:
    device = device or get_device()
    env = gym.make("CartPole-v1")
    scores = []
    for ep in range(n_episodes):
        s, _ = env.reset(seed=7000 + ep)
        score, done = 0.0, False
        while not done:
            with torch.no_grad():
                x = torch.as_tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                a = int(net(x).argmax(dim=1).item())
            s, r, term, trunc, _ = env.step(a)
            done = term or trunc
            score += r
        scores.append(score)
    env.close()
    return float(np.mean(scores))


def train_bc(states, actions, n_samples: int, steps: int = 400, batch_size: int = 64, lr: float = 3e-3, seed: int = 42):
    """Part 1: 行为克隆（监督交叉熵学习）。"""
    set_seed(seed)
    device = get_device()
    idx = np.random.permutation(len(states))[:n_samples]
    s_sub = torch.as_tensor(states[idx], dtype=torch.float32, device=device)
    a_sub = torch.as_tensor(actions[idx], dtype=torch.long, device=device)

    policy = MLP(states.shape[1], 2, hidden_dim=64).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    for _ in range(steps):
        b_idx = torch.randint(0, len(s_sub), (min(batch_size, len(s_sub)),), device=device)
        logits = policy(s_sub[b_idx])
        loss = F.cross_entropy(logits, a_sub[b_idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return evaluate_policy_net(policy, n_episodes=15, device=device)


def train_offline_q(
    states,
    actions,
    rewards,
    next_states,
    dones,
    cql_alpha: float = 0.0,
    steps: int = 2000,
    batch_size: int = 128,
    gamma: float = 0.98,
    lr: float = 1e-3,
    seed: int = 42,
):
    """Part 2: 离线 DQN（cql_alpha=0）与保守 Q 学习 CQL（cql_alpha>0）。"""
    set_seed(seed)
    device = get_device()
    s_all = torch.as_tensor(states, dtype=torch.float32, device=device)
    a_all = torch.as_tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
    r_all = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    ns_all = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    d_all = torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

    q_net = MLP(states.shape[1], 2, hidden_dim=128).to(device)
    target_net = MLP(states.shape[1], 2, hidden_dim=128).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)

    eval_steps, eval_scores, mean_qs = [], [], []
    n_data = len(s_all)

    for step in range(1, steps + 1):
        b_idx = torch.randint(0, n_data, (batch_size,), device=device)
        s_b, a_b, r_b, ns_b, d_b = s_all[b_idx], a_all[b_idx], r_all[b_idx], ns_all[b_idx], d_all[b_idx]

        q_pred_all = q_net(s_b)
        q_data = q_pred_all.gather(1, a_b)

        with torch.no_grad():
            max_next_q = target_net(ns_b).max(dim=1, keepdim=True)[0]
            td_target = r_b + gamma * max_next_q * (1.0 - d_b)

        td_loss = F.mse_loss(q_data, td_target)
        # CQL 保守正则项：压低所有动作的 logsumexp Q 值，抬高数据集中真实动作的 Q 值
        cql_loss = (torch.logsumexp(q_pred_all, dim=1, keepdim=True) - q_data).mean()
        loss = td_loss + cql_alpha * cql_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            target_net.load_state_dict(q_net.state_dict())

        if step % 200 == 0:
            eval_steps.append(step)
            eval_scores.append(evaluate_policy_net(q_net, n_episodes=15, device=device))
            mean_qs.append(float(q_data.mean().item()))

    return np.array(eval_steps), np.array(eval_scores), np.array(mean_qs)


def main(student_id="00000000", student_name="Solution"):
    t0 = time.time()
    configure_matplotlib()
    data_path = ROOT / "labs" / "lab06_bc_cql" / "cartpole_offline_data.npz"
    data = np.load(data_path)

    # Part 1: BC 不同专家样本量对比（分布偏移现象）
    sample_sizes = [30, 150, 2000]
    bc_scores = [
        train_bc(data["expert_states"], data["expert_actions"], n_samples=n, seed=42)
        for n in sample_sizes
    ]
    print("BC Scores -> " + ", ".join(f"N={n}: {sc:.1f}" for n, sc in zip(sample_sizes, bc_scores)))

    # Part 2: 离线 DQN vs CQL（在次优混合数据集上训练）
    steps, dqn_scores, dqn_qs = train_offline_q(
        data["subopt_states"],
        data["subopt_actions"],
        data["subopt_rewards"],
        data["subopt_next_states"],
        data["subopt_dones"],
        cql_alpha=0.0,
        seed=42,
    )
    _, cql_scores, cql_qs = train_offline_q(
        data["subopt_states"],
        data["subopt_actions"],
        data["subopt_rewards"],
        data["subopt_next_states"],
        data["subopt_dones"],
        cql_alpha=1.0,
        seed=42,
    )
    elapsed = time.time() - t0
    print(
        f"Elapsed: {elapsed:.1f}s | Offline DQN: final_score={dqn_scores[-1]:.1f}, final_Q={dqn_qs[-1]:.1f} | "
        f"CQL: final_score={cql_scores[-1]:.1f}, final_Q={cql_qs[-1]:.1f}"
    )
    assert bc_scores[-1] >= 400 and bc_scores[-1] > bc_scores[0]
    assert cql_qs[-1] < dqn_qs[-1] and cql_scores[-1] >= dqn_scores[-1]
    print("[PASS] Lab 06 验收指标已达标！")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    bars = axes[0].bar([str(n) for n in sample_sizes], bc_scores, color=["#e76f51", "#f4a261", "#2a9d8f"])
    for b, sc in zip(bars, bc_scores):
        axes[0].text(b.get_x() + b.get_width() / 2, sc + 10, f"{sc:.0f}", ha="center", fontweight="bold")
    axes[0].set_ylim(0, 560)
    axes[0].set_title("Part 1: BC vs Expert Data Size")
    axes[0].set_xlabel("Number of Expert Transitions")
    axes[0].set_ylabel("Eval Return")

    axes[1].plot(steps, dqn_scores, "-o", label=f"Offline DQN ({dqn_scores[-1]:.0f})", linewidth=2)
    axes[1].plot(steps, cql_scores, "-s", label=f"CQL alpha=1.0 ({cql_scores[-1]:.0f})", linewidth=2)
    axes[1].set_title("Part 2: Offline Eval Return (Suboptimal Data)")
    axes[1].set_xlabel("Gradient Steps")
    axes[1].set_ylabel("Eval Return")
    axes[1].legend()

    axes[2].plot(steps, dqn_qs, "-o", label=f"Offline DQN Q ({dqn_qs[-1]:.1f})", linewidth=2)
    axes[2].plot(steps, cql_qs, "-s", label=f"CQL Q ({cql_qs[-1]:.1f})", linewidth=2)
    axes[2].axhline(50.0, color="gray", linestyle="--", alpha=0.7, label="Max Theoretical Q (~50)")
    axes[2].set_title("Part 2: Estimated Q-Value (OOD Check)")
    axes[2].set_xlabel("Gradient Steps")
    axes[2].set_ylabel("Mean Q(s, a)")
    axes[2].legend()

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    summary = f"BC_2000={bc_scores[-1]:.0f}, OffDQN={dqn_scores[-1]:.0f}(Q={dqn_qs[-1]:.0f}), CQL={cql_scores[-1]:.0f}(Q={cql_qs[-1]:.0f})"
    save_lab_figure(fig, "Lab06", student_id, student_name, summary)
    plt.close(fig)


if __name__ == "__main__":
    main()
