"""Lab 02 参考答案：FrozenLake 中的价值迭代（DP）与无模型值估计（MC vs TD）。"""
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.rl_utils import set_seed, configure_matplotlib, save_lab_figure


def value_iteration(P, n_states: int, n_actions: int, gamma: float = 0.95, theta: float = 1e-8):
    """价值迭代：返回最优状态价值 V*、最优确定性策略 policy 与迭代次数。"""
    V = np.zeros(n_states, dtype=np.float64)
    iters = 0
    while True:
        delta = 0.0
        new_V = np.zeros_like(V)
        for s in range(n_states):
            q_sa = [
                sum(prob * (r + gamma * V[next_s] * (1.0 - float(done))) for prob, next_s, r, done in P[s][a])
                for a in range(n_actions)
            ]
            new_V[s] = max(q_sa)
            delta = max(delta, abs(new_V[s] - V[s]))
        V = new_V
        iters += 1
        if delta < theta:
            break

    policy = np.zeros(n_states, dtype=np.int64)
    for s in range(n_states):
        q_sa = [
            sum(prob * (r + gamma * V[next_s] * (1.0 - float(done))) for prob, next_s, r, done in P[s][a])
            for a in range(n_actions)
        ]
        policy[s] = int(np.argmax(q_sa))
    return V, policy, iters


def policy_evaluation_dp(P, policy_probs, gamma: float = 0.95, theta: float = 1e-10):
    """给定随机策略矩阵 policy_probs[s, a]，用 DP 精确计算真值 V^pi。"""
    n_states, n_actions = policy_probs.shape
    V = np.zeros(n_states, dtype=np.float64)
    while True:
        delta = 0.0
        new_V = np.zeros_like(V)
        for s in range(n_states):
            v_s = 0.0
            for a in range(n_actions):
                if policy_probs[s, a] == 0:
                    continue
                q_sa = sum(
                    prob * (r + gamma * V[next_s] * (1.0 - float(done)))
                    for prob, next_s, r, done in P[s][a]
                )
                v_s += policy_probs[s, a] * q_sa
            new_V[s] = v_s
            delta = max(delta, abs(new_V[s] - V[s]))
        V = new_V
        if delta < theta:
            break
    return V


def mc_prediction(env, policy_probs, V_true, episodes: int = 1500, gamma: float = 0.95, alpha: float = 0.03):
    """增量式蒙特卡洛（MC）策略评估（已提供作对比）。"""
    V = np.zeros(env.observation_space.n, dtype=np.float64)
    rmses = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        traj = []
        done = False
        while not done:
            a = int(np.random.choice(env.action_space.n, p=policy_probs[obs]))
            next_obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            traj.append((obs, r))
            obs = next_obs
        G = 0.0
        for s, r in reversed(traj):
            G = r + gamma * G
            V[s] += alpha * (G - V[s])
        rmses.append(float(np.sqrt(np.mean((V - V_true) ** 2))))
    return V, np.array(rmses)


def td0_prediction(env, policy_probs, V_true, episodes: int = 1500, gamma: float = 0.95, alpha: float = 0.03):
    """时序差分 TD(0) 策略评估。"""
    V = np.zeros(env.observation_space.n, dtype=np.float64)
    rmses = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            a = int(np.random.choice(env.action_space.n, p=policy_probs[obs]))
            next_obs, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            td_target = r + gamma * V[next_obs] * (1.0 - float(terminated))
            V[obs] += alpha * (td_target - V[obs])
            obs = next_obs
        rmses.append(float(np.sqrt(np.mean((V - V_true) ** 2))))
    return V, np.array(rmses)


def evaluate_policy(env, policy, n_episodes: int = 300) -> float:
    wins = 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=10000 + ep)
        done = False
        while not done:
            obs, r, terminated, truncated, _ = env.step(int(policy[obs]))
            done = terminated or truncated
            if r > 0:
                wins += 1
    return wins / n_episodes


def main(student_id="00000000", student_name="Solution"):
    set_seed(42)
    configure_matplotlib()

    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    P = env.unwrapped.P
    gamma = 0.95

    # Part 1: 价值迭代
    V_opt, pi_opt, iters = value_iteration(P, n_states, n_actions, gamma=gamma)
    win_rate = evaluate_policy(env, pi_opt, n_episodes=300)
    print(f"Value Iteration converged in {iters} iterations | Eval Success Rate: {win_rate*100:.1f}%")

    # Part 2: 构造一个 0.8 最优 + 0.2 随机的混合策略，对比 MC 与 TD(0) 估值误差
    eval_policy_probs = np.full((n_states, n_actions), 0.2 / n_actions)
    for s in range(n_states):
        eval_policy_probs[s, pi_opt[s]] += 0.8
    V_true = policy_evaluation_dp(P, eval_policy_probs, gamma=gamma)

    set_seed(42)
    _, mc_rmse = mc_prediction(env, eval_policy_probs, V_true, episodes=1500, gamma=gamma, alpha=0.03)
    set_seed(42)
    _, td_rmse = td0_prediction(env, eval_policy_probs, V_true, episodes=1500, gamma=gamma, alpha=0.03)
    env.close()

    print(f"Final RMSE -> MC: {mc_rmse[-1]:.4f} | TD(0): {td_rmse[-1]:.4f}")
    assert win_rate >= 0.65, f"Win rate too low: {win_rate}"
    assert mc_rmse[-1] < 0.08 and td_rmse[-1] < 0.08
    print("[PASS] Lab 02 验收指标已达标！")

    # 绘图：左图 V* 热力图 + 最优策略箭头，右图 MC vs TD RMSE 曲线
    arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
    desc = env.unwrapped.desc.astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    im = axes[0].imshow(V_opt.reshape(4, 4), cmap="YlGnBu", vmin=0, vmax=max(V_opt.max(), 1e-6))
    for r in range(4):
        for c in range(4):
            s = r * 4 + c
            cell = desc[r, c]
            txt = f"{cell}\n{V_opt[s]:.2f}" if cell in ("H", "G") else f"{arrows[pi_opt[s]]}\n{V_opt[s]:.2f}"
            color = "white" if V_opt[s] > 0.5 * V_opt.max() else "black"
            axes[0].text(c, r, txt, ha="center", va="center", fontsize=11, color=color, fontweight="bold")
    axes[0].set_title(f"Value Iteration V* & Policy (Win={win_rate*100:.1f}%)")
    axes[0].set_xticks(range(4))
    axes[0].set_yticks(range(4))
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    axes[1].plot(mc_rmse, label=f"MC (final={mc_rmse[-1]:.4f})", alpha=0.85, linewidth=1.8)
    axes[1].plot(td_rmse, label=f"TD(0) (final={td_rmse[-1]:.4f})", alpha=0.9, linewidth=1.8)
    axes[1].set_title("Model-Free Value Estimation RMSE vs Exact DP")
    axes[1].set_xlabel("Episodes")
    axes[1].set_ylabel("RMSE")
    axes[1].legend()

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    summary = f"VI_Win={win_rate*100:.1f}%, MC_RMSE={mc_rmse[-1]:.4f}, TD_RMSE={td_rmse[-1]:.4f}"
    save_lab_figure(fig, "Lab02", student_id, student_name, summary)
    plt.close(fig)


if __name__ == "__main__":
    main()
