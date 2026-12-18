# Lab 04：深度 Q 网络及其改进（DQN & Double DQN）

- **对应理论课件**：第 6 讲《近似逼近方法》+ 第 7 讲《深度强化学习价值方法》
- **预估课堂耗时**：45–55 分钟
- **CPU 运行时间**：~30 秒（3060 GPU 约 8 秒）
- **当堂提交物**：`outputs/<学号>_<姓名>_Lab04.png` + 运行后的 `lab04_dqn.ipynb`

---

## 1. 实验目的

从表格型 Q-Learning 跨越到神经网络函数近似，在连续状态控制环境 `CartPole-v1`（倒立摆）上：
1. 掌握 **DQN** 的两大稳定化核心机制：**经验回放（Experience Replay）**与**目标网络（Target Network）**。
2. 仅通过改动 2 行目标值计算代码，升级为 **Double DQN**，体会如何缓解 Q 值的过估计问题。

---

## 2. 核心公式回顾

给定一个小批量采样 $(s, a, r, s', \text{done})$，训练网络为 $Q_\theta$，目标网络为 $Q_{\theta^-}$：

1. **DQN 目标值**：
   $$y_i = r_i + \gamma (1 - \text{done}_i) \max_{a'} Q_{\theta^-}(s'_i, a')$$
2. **Double DQN 目标值**（用训练网络选动作，用目标网络估值）：
   $$a^* = \arg\max_{a'} Q_\theta(s'_i, a'), \qquad y_i = r_i + \gamma (1 - \text{done}_i) Q_{\theta^-}(s'_i, a^*)$$
3. **损失函数**：
   $$\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^B \big(Q_\theta(s_i, a_i) - y_i\big)^2$$

---

## 3. 课堂任务（共 2 处 `# TODO`，约 12 行代码）

打开 [`lab04_dqn.ipynb`](lab04_dqn.ipynb)：
1. 在 `DQNAgent.update()` 中补全当前 `q_values` 提取、DQN 与 Double DQN 的 `td_targets` 计算、MSE 损失反向传播与目标网络定期同步（约 12 行）。
2. 运行训练与对比单元格（约 30 秒），观察 DQN 与 Double DQN 的回报曲线及估计 Q 值曲线。

---

## 4. 当堂验收标准

- DQN 与 Double DQN 在 `CartPole-v1` 上测试平均分均 ≥ 400（满分 500）；
- 自动保存 `outputs/<学号>_<姓名>_Lab04.png`。

---

## 5. 课后实验报告思考题

1. 将目标网络同步周期 `target_update = 10` 改为 `1`（等价于去掉目标网络）重新运行一次，附对比图说明目标网络对训练稳定性的影响。
2. 结合公式解释为什么标准 DQN 会出现 Q 值过估计，以及 Double DQN 如何缓解这一问题。
