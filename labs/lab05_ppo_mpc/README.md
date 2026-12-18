# Lab 05：策略优化（极简 PPO）与基于模型规划（打靶法 MPC）

- **对应理论课件**：第 8 讲《深度强化学习策略方法》+ 第 9 讲《基于模型的深度强化学习》
- **预估课堂耗时**：45–55 分钟
- **CPU 运行时间**：~35 秒（PPO ~30 秒 + MPC ~5 秒）
- **当堂提交物**：`outputs/<学号>_<姓名>_Lab05.png` + 运行后的 `lab05_ppo_mpc.ipynb`

---

## 1. 实验目的

同时体验**无模型策略优化**与**基于模型规划**两条重要技术路线：
1. 在 `CartPole-v1` 上实现极简 **PPO-Clip（近端策略优化）**，体会用裁剪目标替代 TRPO 复杂二阶约束的简洁与稳定。
2. 在连续动作环境 `Pendulum-v1` 上实现 **随机打靶法（Random Shooting MPC）**，不训练任何策略网络，仅靠环境动力学模型滚动推演把倒立摆稳稳立起。

---

## 2. 核心公式回顾

1. **PPO-Clip 裁剪代理目标**（设重要性比率 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$，优势估计为 $\hat{A}_t$）：
   $$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \Big[\min\big(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\hat{A}_t\big)\Big]$$
2. **打靶法 MPC**：
   在当前状态 $s_t$ 下，随机采样 $K$ 条长度为 $H$ 的候选动作序列，用动力学模型前向推演计算每条序列的累计奖励，**只执行最优序列的第 1 个动作**，下一步重新规划（Receding Horizon Control）。

---

## 3. 课堂任务（共 2 处 `# TODO`，约 18 行代码）

打开 [`lab05_ppo_mpc.ipynb`](lab05_ppo_mpc.ipynb)：
1. 在 `PPOAgent.update()` 中补全重要性比率 `ratio`、裁剪目标 `surr1 / surr2` 与 Actor/Critic 损失（约 10 行，GAE 优势计算已由模板提供）。
2. 在 `random_shooting_mpc()` 中补全并行轨迹推演、选最优动作序列与返回首动作（约 8 行，Pendulum 单步动力学模型已由模板提供）。
3. 运行最后一个单元格，导出对比图。

---

## 4. 当堂验收标准

- PPO 在 `CartPole-v1` 上测试平均分 ≥ 400；
- 打靶法 MPC 在 `Pendulum-v1` 上 200 步总回报 > -300（且摆杆后半程稳定直立在角度 0 附近）；
- 自动保存 `outputs/<学号>_<姓名>_Lab05.png`。

---

## 5. 课后实验报告思考题

1. 将 PPO 裁剪阈值 `clip_eps` 分别设为 `0.05`、`0.2`、`0.8`，观察训练曲线的收敛速度与波动变化。
2. 对比本次实验中的 PPO（Model-Free）与打靶法 MPC（Model-Based）：谁需要更多环境交互训练样本？谁在推理时的单步决策速度更快？当环境动力学模型存在较大误差时，MPC 规划步长 `H` 是越长越好吗？
