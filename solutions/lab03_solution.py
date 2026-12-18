"""Lab 03 参考答案：CliffWalking 中的 SARSA、Q-Learning 与 Dyna-Q。"""
from pathlib import Path
import sys
import random
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.rl_utils import set_seed, moving_average, configure_matplotlib, save_lab_figure


class BaseTabularAgent:
    def __init__(self, n_states: int, n_actions: int, alpha: float = 0.1, gamma: float = 0.95, epsilon: float = 0.1):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

    def select_action(self, state: int, greedy: bool = False) -> int:
        if not greedy and np.random.random() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        max_q = np.max(self.Q[state])
        best_actions = np.flatnonzero(np.isclose(self.Q[state], max_q))
        return int(np.random.choice(best_actions))


class SarsaAgent(BaseTabularAgent):
    def update(self, s, a, r, s_next, a_next, terminated):
        td_target = r + self.gamma * self.Q[s_next, a_next] * (1.0 - float(terminated))
        self.Q[s, a] += self.alpha * (td_target - self.Q[s, a])


class QLearningAgent(BaseTabularAgent):
    def update(self, s, a, r, s_next, terminated):
        td_target = r + self.gamma * np.max(self.Q[s_next]) * (1.0 - float(terminated))
        self.Q[s, a] += self.alpha * (td_target - self.Q[s, a])


class DynaQAgent(QLearningAgent):
    def __init__(self, n_states, n_actions, n_planning: int = 10, **kwargs):
        super().__init__(n_states, n_actions, **kwargs)
        self.n_planning = n_planning
        self.model = {}

    def update(self, s, a, r, s_next, terminated):
        # 1. 真实经验直接更新 Q 表
        super().update(s, a, r, s_next, terminated)
        # 2. 更新确定性表格模型
        self.model[(s, a)] = (r, s_next, terminated)
        # 3. 模拟规划更新 n_planning 次
        if self.n_planning > 0:
            keys = list(self.model.keys())
            for _ in range(self.n_planning):
                ms, ma = random.choice(keys)
                mr, ms_next, mterm = self.model[(ms, ma)]
                super().update(ms, ma, mr, ms_next, mterm)


def train_sarsa(env, agent: SarsaAgent, episodes: int = 500, max_steps: int = 200):
    returns = []
    for ep in range(episodes):
        s, _ = env.reset(seed=ep)
        a = agent.select_action(s)
        ep_ret = 0.0
        for _ in range(max_steps):
            s_next, r, terminated, truncated, _ = env.step(a)
            a_next = agent.select_action(s_next)
            agent.update(s, a, r, s_next, a_next, terminated)
            ep_ret += r
            s, a = s_next, a_next
            if terminated or truncated:
                break
        returns.append(ep_ret)
    return np.array(returns)


def train_q_based(env, agent: QLearningAgent, episodes: int = 500, max_steps: int = 200):
    returns = []
    for ep in range(episodes):
        s, _ = env.reset(seed=ep)
        ep_ret = 0.0
        for _ in range(max_steps):
            a = agent.select_action(s)
            s_next, r, terminated, truncated, _ = env.step(a)
            agent.update(s, a, r, s_next, terminated)
            ep_ret += r
            s = s_next
            if terminated or truncated:
                break
        returns.append(ep_ret)
    return np.array(returns)


def rollout_greedy_path(env, agent: BaseTabularAgent, max_steps: int = 60):
    s, _ = env.reset(seed=0)
    coords = [(s // 12, s % 12)]
    for _ in range(max_steps):
        a = agent.select_action(s, greedy=True)
        s, _, terminated, truncated, _ = env.step(a)
        coords.append((s // 12, s % 12))
        if terminated or truncated:
            break
    return coords


def main(student_id="00000000", student_name="Solution"):
    configure_matplotlib()
    env = gym.make("CliffWalking-v0")
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    # Part 1: SARSA vs Q-Learning
    set_seed(42)
    sarsa_agent = SarsaAgent(n_states, n_actions, alpha=0.1, gamma=0.95, epsilon=0.1)
    sarsa_ret = train_sarsa(env, sarsa_agent, episodes=500)
    sarsa_path = rollout_greedy_path(env, sarsa_agent)

    set_seed(42)
    q_agent = QLearningAgent(n_states, n_actions, alpha=0.1, gamma=0.95, epsilon=0.1)
    q_ret = train_q_based(env, q_agent, episodes=500)
    q_path = rollout_greedy_path(env, q_agent)

    # Part 2: Dyna-Q 不同规划步数对比
    dyna_curves = {}
    for n_plan in [0, 2, 20]:
        set_seed(42)
        dyna_agent = DynaQAgent(n_states, n_actions, n_planning=n_plan, alpha=0.1, gamma=0.95, epsilon=0.1)
        dyna_curves[n_plan] = train_q_based(env, dyna_agent, episodes=150)
    env.close()

    sarsa_tail = float(np.mean(sarsa_ret[-50:]))
    q_tail = float(np.mean(q_ret[-50:]))
    print(f"Last-50 Return -> SARSA: {sarsa_tail:.1f} (len={len(sarsa_path)-1}) | Q-Learning: {q_tail:.1f} (len={len(q_path)-1})")
    print(f"Dyna-Q Ep 10-40 Mean -> n=0: {np.mean(dyna_curves[0][10:40]):.1f} | n=20: {np.mean(dyna_curves[20][10:40]):.1f}")
    assert sarsa_tail > -35 and q_tail > -80
    assert np.mean(dyna_curves[20][10:40]) > np.mean(dyna_curves[0][10:40])
    print("[PASS] Lab 03 验收指标已达标！")

    # 绘图：左图 SARSA vs Q-Learning 路径，右图 Dyna-Q 加速曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    grid = np.zeros((4, 12))
    grid[3, 1:11] = -1.0  # Cliff
    grid[3, 0] = 0.5      # Start
    grid[3, 11] = 1.0     # Goal
    axes[0].imshow(grid, cmap="RdYlGn", alpha=0.55)
    axes[0].text(0, 3, "S", ha="center", va="center", fontweight="bold", fontsize=12)
    axes[0].text(11, 3, "G", ha="center", va="center", fontweight="bold", fontsize=12)
    axes[0].text(5.5, 3, "C L I F F (-100)", ha="center", va="center", color="darkred", fontweight="bold")
    sr, sc = zip(*sarsa_path)
    qr, qc = zip(*q_path)
    axes[0].plot(sc, sr, "-o", color="#1f77b4", linewidth=2.2, markersize=4, label=f"SARSA (steps={len(sarsa_path)-1})")
    axes[0].plot(qc, qr, "--s", color="#d62728", linewidth=2.0, markersize=4, label=f"Q-Learning (steps={len(q_path)-1})")
    axes[0].set_title("Learned Paths on CliffWalking-v0")
    axes[0].set_xticks(range(12))
    axes[0].set_yticks(range(4))
    axes[0].legend(loc="upper right")

    for n_plan, curve in dyna_curves.items():
        axes[1].plot(moving_average(curve, 11), linewidth=2, label=f"Dyna-Q (n_planning={n_plan})")
    axes[1].set_title("Dyna-Q Planning Speedup (First 150 Episodes)")
    axes[1].set_xlabel("Episodes")
    axes[1].set_ylabel("Smoothed Return")
    axes[1].set_ylim(-200, 0)
    axes[1].legend()

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    summary = f"SARSA_ret={sarsa_tail:.1f}, QL_steps={len(q_path)-1}, Dyna20_early={np.mean(dyna_curves[20][10:40]):.1f}"
    save_lab_figure(fig, "Lab03", student_id, student_name, summary)
    plt.close(fig)


if __name__ == "__main__":
    main()
