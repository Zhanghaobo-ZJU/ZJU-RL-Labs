"""生成 Lab 06 所需的轻量离线数据集 cartpole_offline_data.npz（< 300KB）。

包含两份静态数据：
1. expert_* : 由训练好的 CartPole 专家策略采集的 3000 条高质量转移（用于模仿学习 BC）。
2. subopt_* : 由 15% 专家 + 85% 弱噪声策略采集的 1500 条次优混合转移（用于离线 DQN vs CQL 对比）。
"""
from pathlib import Path
import sys
import numpy as np
import gymnasium as gym
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.rl_utils import set_seed
from solutions.lab05_solution import PPOAgent


def train_expert():
    set_seed(0)
    env = gym.make("CartPole-v1")
    agent = PPOAgent(env.observation_space.shape[0], env.action_space.n)
    for ep in range(180):
        s, _ = env.reset(seed=ep)
        traj = {"states": [], "actions": [], "log_probs": [], "rewards": [], "next_states": [], "dones": []}
        done = False
        while not done:
            a, lp = agent.select_action(s)
            ns, r, term, trunc, _ = env.step(a)
            done = term or trunc
            traj["states"].append(s)
            traj["actions"].append(a)
            traj["log_probs"].append(lp)
            traj["rewards"].append(r)
            traj["next_states"].append(ns)
            traj["dones"].append(float(term))
            s = ns
        agent.update(traj)
    env.close()
    return agent


def collect_transitions(agent, n_steps: int, noise_prob: float, seed: int):
    env = gym.make("CartPole-v1")
    states, actions, rewards, next_states, dones = [], [], [], [], []
    ep = 0
    while len(states) < n_steps:
        s, _ = env.reset(seed=seed + ep)
        ep += 1
        done = False
        while not done and len(states) < n_steps:
            if np.random.random() < noise_prob:
                a = int(np.random.randint(env.action_space.n))
            else:
                a, _ = agent.select_action(s, greedy=True)
            ns, r, term, trunc, _ = env.step(a)
            done = term or trunc
            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(ns)
            dones.append(float(term))
            s = ns
    env.close()
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(rewards, dtype=np.float32),
        np.asarray(next_states, dtype=np.float32),
        np.asarray(dones, dtype=np.float32),
    )


def main():
    print("Training lightweight expert policy for dataset generation...")
    agent = train_expert()
    set_seed(123)
    ex_s, ex_a, ex_r, ex_ns, ex_d = collect_transitions(agent, n_steps=3000, noise_prob=0.0, seed=1000)
    # 构造次优混合数据：前半段 30% 噪声专家，后半段随机探索
    s1, a1, r1, ns1, d1 = collect_transitions(agent, n_steps=800, noise_prob=0.35, seed=2000)
    s2, a2, r2, ns2, d2 = collect_transitions(agent, n_steps=1200, noise_prob=0.95, seed=3000)
    sub_s = np.concatenate([s1, s2], axis=0)
    sub_a = np.concatenate([a1, a2], axis=0)
    sub_r = np.concatenate([r1, r2], axis=0)
    sub_ns = np.concatenate([ns1, ns2], axis=0)
    sub_d = np.concatenate([d1, d2], axis=0)

    out_path = Path(__file__).resolve().parent / "cartpole_offline_data.npz"
    np.savez_compressed(
        out_path,
        expert_states=ex_s,
        expert_actions=ex_a,
        subopt_states=sub_s,
        subopt_actions=sub_a,
        subopt_rewards=sub_r,
        subopt_next_states=sub_ns,
        subopt_dones=sub_d,
    )
    print(f"Dataset saved to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
