# Lab 01：多臂老虎机与探索-利用权衡

- **对应理论课件**：第 1 讲《强化学习简介 & 探索与利用》
- **预估课堂耗时**：30–40 分钟（含验证课程 Python 环境）
- **CPU 运行时间**：< 2 秒
- **当堂提交物**：`outputs/<学号>_<姓名>_Lab01.png` + 运行后的 `lab01_bandit.ipynb`

---

## 1. 实验目的

1. 跑通课程基础环境（运行根目录 `python check_env.py`）。
2. 理解无状态强化学习（多臂老虎机）中的**探索（Exploration）与利用（Exploitation）**权衡。
3. 亲手实现并对比四种经典策略在 10 臂伯努利老虎机上的累积懊悔（Cumulative Regret）：
   - 固定 `ε-greedy`
   - 衰减 `ε-greedy`（模板已提供，作为参考示例）
   - 上置信界算法 `UCB`
   - 贝叶斯采样算法 `Thompson Sampling`

---

## 2. 核心公式回顾

设第 $k$ 个臂的当前拉动次数为 $N(k)$，增量估计的平均收益为 $\hat{Q}(k)$，总时间步为 $t$：

1. **增量均值更新**：
   $$\hat{Q}(k) \leftarrow \hat{Q}(k) + \frac{1}{N(k)}\big(r - \hat{Q}(k)\big)$$
2. **$\epsilon$-greedy**：以概率 $\epsilon$ 随机均匀选臂，以概率 $1 - \epsilon$ 选择 $\arg\max_k \hat{Q}(k)$。
3. **UCB（上置信界）**：
   $$a_t = \arg\max_k \left[\hat{Q}(k) + c \sqrt{\frac{\ln(t + 1)}{2(N(k) + 1)}}\right]$$
4. **Thompson Sampling（伯努利奖励 Beta 共轭先验）**：
   维护每个臂的成功次数 $a_k$ 与失败次数 $b_k$（均初始化为 1），每步从 $\text{Beta}(a_k, b_k)$ 采样 $\theta_k$，选 $\arg\max_k \theta_k$，若回报为 1 则 $a_k \leftarrow a_k + 1$，否则 $b_k \leftarrow b_k + 1$。

---

## 3. 课堂任务（共 3 处 `# TODO`，约 15 行代码）

打开 [`lab01_bandit.ipynb`](lab01_bandit.ipynb)：
1. 修改第 1 个代码块中的 `STUDENT_ID` 与 `STUDENT_NAME`。
2. 完成 `EpsilonGreedy.run_one_step()`（约 5 行）。
3. 完成 `UCB.run_one_step()`（约 5 行）。
4. 完成 `ThompsonSampling.run_one_step()`（约 5 行）。
5. 运行最后一个单元格，检查当堂验收指标并导出结果图。

---

## 4. 当堂验收标准

在 5000 步的 10 臂老虎机实验中：
- `UCB` 与 `Thompson Sampling` 的最终累积 Regret 均明显低于固定 `ε-greedy (ε=0.1)`；
- 自动生成并保存 `outputs/<学号>_<姓名>_Lab01.png`。

---

## 5. 课后实验报告思考题

1. 尝试将固定 `ε-greedy` 的 `ε` 改为 `0.01`、`0.1`、`0.3`，截图对比它们的累积 Regret 曲线并解释原因。
2. 为什么固定 `ε-greedy` 的总 Regret 会呈线性增长，而衰减 `ε-greedy`、UCB 和 Thompson Sampling 的 Regret 增速会逐渐变缓？
