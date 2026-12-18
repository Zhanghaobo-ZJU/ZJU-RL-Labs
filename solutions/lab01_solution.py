"""Lab 01 参考答案：多臂老虎机与探索-利用权衡。"""
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.rl_utils import set_seed, configure_matplotlib, save_lab_figure


class BernoulliBandit:
    """K 臂伯努利老虎机环境。"""

    def __init__(self, k: int = 10, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.k = k
        self.probs = rng.uniform(0.0, 1.0, size=k)
        self.best_idx = int(np.argmax(self.probs))
        self.best_prob = float(self.probs[self.best_idx])
        self.rng = np.random.default_rng(seed + 100)

    def step(self, action: int) -> float:
        return 1.0 if self.rng.random() < self.probs[action] else 0.0


class Solver:
    """多臂老虎机算法基类。"""

    def __init__(self, bandit: BernoulliBandit):
        self.bandit = bandit
        self.counts = np.zeros(bandit.k, dtype=np.int64)
        self.regret = 0.0
        self.regrets = []

    def run_one_step(self) -> int:
        raise NotImplementedError

    def run(self, num_steps: int = 5000):
        for _ in range(num_steps):
            k = self.run_one_step()
            self.counts[k] += 1
            self.regret += self.bandit.best_prob - self.bandit.probs[k]
            self.regrets.append(self.regret)
        return np.array(self.regrets)


class DecayingEpsilonGreedy(Solver):
    """衰减 ε-greedy（示例实现）。"""

    def __init__(self, bandit: BernoulliBandit, init_prob: float = 1.0):
        super().__init__(bandit)
        self.estimates = np.full(bandit.k, init_prob, dtype=np.float64)
        self.total_count = 0

    def run_one_step(self) -> int:
        self.total_count += 1
        eps = 1.0 / self.total_count
        if np.random.random() < eps:
            k = np.random.randint(0, self.bandit.k)
        else:
            k = int(np.argmax(self.estimates))
        r = self.bandit.step(k)
        self.estimates[k] += (r - self.estimates[k]) / (self.counts[k] + 1)
        return k


class EpsilonGreedy(Solver):
    """固定 ε-greedy 算法。"""

    def __init__(self, bandit: BernoulliBandit, epsilon: float = 0.1, init_prob: float = 1.0):
        super().__init__(bandit)
        self.epsilon = epsilon
        self.estimates = np.full(bandit.k, init_prob, dtype=np.float64)

    def run_one_step(self) -> int:
        if np.random.random() < self.epsilon:
            k = np.random.randint(0, self.bandit.k)
        else:
            k = int(np.argmax(self.estimates))
        r = self.bandit.step(k)
        self.estimates[k] += (r - self.estimates[k]) / (self.counts[k] + 1)
        return k


class UCB(Solver):
    """上置信界（Upper Confidence Bound）算法。"""

    def __init__(self, bandit: BernoulliBandit, coef: float = 1.0, init_prob: float = 1.0):
        super().__init__(bandit)
        self.coef = coef
        self.estimates = np.full(bandit.k, init_prob, dtype=np.float64)
        self.total_count = 0

    def run_one_step(self) -> int:
        self.total_count += 1
        ucb = self.estimates + self.coef * np.sqrt(
            np.log(self.total_count) / (2.0 * (self.counts + 1.0))
        )
        k = int(np.argmax(ucb))
        r = self.bandit.step(k)
        self.estimates[k] += (r - self.estimates[k]) / (self.counts[k] + 1)
        return k


class ThompsonSampling(Solver):
    """汤普森采样（Beta-Bernoulli 共轭先验）。"""

    def __init__(self, bandit: BernoulliBandit):
        super().__init__(bandit)
        self._a = np.ones(bandit.k, dtype=np.float64)
        self._b = np.ones(bandit.k, dtype=np.float64)

    def run_one_step(self) -> int:
        samples = np.random.beta(self._a, self._b)
        k = int(np.argmax(samples))
        r = self.bandit.step(k)
        self._a[k] += r
        self._b[k] += 1.0 - r
        return k


def main(student_id="00000000", student_name="Solution"):
    configure_matplotlib()
    num_steps = 5000
    n_runs = 20

    algo_specs = [
        ("Eps-Greedy (0.1)", lambda b: EpsilonGreedy(b, epsilon=0.1)),
        ("Decaying Eps-Greedy", lambda b: DecayingEpsilonGreedy(b)),
        ("UCB (c=1.0)", lambda b: UCB(b, coef=1.0)),
        ("Thompson Sampling", lambda b: ThompsonSampling(b)),
    ]

    mean_regrets = {}
    for name, ctor in algo_specs:
        runs = []
        for s in range(n_runs):
            set_seed(s)
            bandit = BernoulliBandit(k=10, seed=s)
            solver = ctor(bandit)
            runs.append(solver.run(num_steps))
        mean_regrets[name] = np.mean(runs, axis=0)
        print(f"{name:22s} | Final Mean Regret: {mean_regrets[name][-1]:7.2f}")

    assert mean_regrets["UCB (c=1.0)"][-1] < mean_regrets["Eps-Greedy (0.1)"][-1]
    assert mean_regrets["Thompson Sampling"][-1] < mean_regrets["Eps-Greedy (0.1)"][-1]
    print("[PASS] Lab 01 验收指标已达标！")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, curve in mean_regrets.items():
        ax.plot(curve, label=f"{name} ({curve[-1]:.1f})", linewidth=2)
    ax.set_title("Lab 01: 10-Armed Bandit Cumulative Regret (Avg over 20 Seeds)")
    ax.set_xlabel("Time Steps")
    ax.set_ylabel("Cumulative Regret")
    ax.legend()
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    summary = (
        f"Eps0.1={mean_regrets['Eps-Greedy (0.1)'][-1]:.1f}, "
        f"UCB={mean_regrets['UCB (c=1.0)'][-1]:.1f}, "
        f"TS={mean_regrets['Thompson Sampling'][-1]:.1f}"
    )
    save_lab_figure(fig, "Lab01", student_id, student_name, summary)
    plt.close(fig)


if __name__ == "__main__":
    main()
