# Lab 03：悬崖寻路中的 SARSA、Q-Learning 与 Dyna-Q 规划加速

- **对应理论课件**：第 4 讲《无模型控制》+ 第 5 讲《规划与学习》
- **预估课堂耗时**：40–50 分钟
- **CPU 运行时间**：< 3 秒
- **当堂提交物**：`outputs/<学号>_<姓名>_Lab03.png` + 运行后的 `lab03_sarsa_qlearning_dynaq.ipynb`

---

## 1. 实验目的

在经典的 4×12 悬崖漫步环境 `CliffWalking-v0` 中：
1. 实现并对比 **SARSA（On-Policy）** 与 **Q-Learning（Off-Policy）** 两种无模型时序差分控制算法，直观观察两者学出的不同路线。
2. 在 Q-Learning 基础上增加一个表格环境模型，升级为 **Dyna-Q**，验证基于模型的模拟规划（Planning）如何显著减少真实交互回合数。

---

## 2. 核心公式回顾

1. **SARSA（在线策略，使用实际即将执行的下一动作 $a'$）**：
   $$Q(s, a) \leftarrow Q(s, a) + \alpha \big[r + \gamma Q(s', a')(1 - \text{done}) - Q(s, a)\big]$$
2. **Q-Learning（离线策略，对下一状态取最大 Q 值）**：
   $$Q(s, a) \leftarrow Q(s, a) + \alpha \big[r + \gamma \max_{a'} Q(s', a')(1 - \text{done}) - Q(s, a)\big]$$
3. **Dyna-Q**：每执行 1 步真实交互，先用真实样本做 1 次 Q-Learning 更新并记录模型 $\text{Model}[(s, a)] = (r, s', \text{done})$，随后随机抽取 $n$ 次历史 $(s, a)$ 用模型预测结果再做 $n$ 次模拟 Q-Learning 更新。

---

## 3. 课堂任务（共 3 处 `# TODO`，约 15 行代码）

打开 [`lab03_sarsa_qlearning_dynaq.ipynb`](lab03_sarsa_qlearning_dynaq.ipynb)：
1. 补全 `SarsaAgent.update()`（约 3 行）。
2. 补全 `QLearningAgent.update()`（约 3 行）。
3. 补全 `DynaQAgent.update()` 中的模型记录与 `n_planning` 步模拟规划循环（约 8 行）。
4. 运行最后一个单元格，生成路径可视化与收敛曲线图。

---

## 4. 当堂验收标准

- 在 `CliffWalking-v0` 上，SARSA 与 Q-Learning 均成功找到通往终点的路径（后期滑动平均回报 > -35）；
- Dyna-Q 在 `n_planning = 20` 时的收敛速度明显快于 `n_planning = 0`（纯 Q-Learning）；
- 自动保存 `outputs/<学号>_<姓名>_Lab03.png`。

---

## 5. 课后实验报告思考题

1. 观察结果图中的路径可视化：为什么 SARSA 学会绕行远离悬崖的“安全上方路线”，而 Q-Learning 会沿着悬崖边缘走出最短路径？在训练期间（带 `ε-greedy` 探索时）谁的平均回报更高？
2. 结合第 5 讲课件思考：如果环境发生动态变化（如原来畅通的走廊突然出现障碍，或突然出现捷径），朴素 Dyna-Q 会遇到什么问题？该如何缓解？
