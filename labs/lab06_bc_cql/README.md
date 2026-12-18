# Lab 06：静态数据学习——行为克隆（BC）与保守 Q 学习（CQL）

- **对应理论课件**：第 10 讲《模仿学习》+ 第 11 讲《离线强化学习》
- **预估课堂耗时**：35–45 分钟
- **CPU 运行时间**：~20 秒
- **当堂提交物**：`outputs/<学号>_<姓名>_Lab06.png` + 运行后的 `lab06_bc_cql.ipynb`

---

## 1. 实验目的

在**全程不与环境交互采样**的设定下，使用随堂下发的极小静态数据集 [`cartpole_offline_data.npz`](cartpole_offline_data.npz)（< 300 KB，内含“专家轨迹”与“次优混合轨迹”）：
1. 实现**行为克隆（Behavior Cloning, BC）**，通过对比少量专家样本与足量专家样本的测试得分，直观感受模仿学习的**分布偏移（Distribution Shift）**。
2. 在次优混合离线数据上先直接运行离线 DQN（观察 Q 值虚高与策略崩溃，即 **OOD 外延误差**），再仅加入 **4 行 CQL 保守惩罚项**，观察 Q 值被压稳且策略表现显著提升。

---

## 2. 核心公式回顾

1. **行为克隆（BC）**：对离散动作任务等价于监督交叉熵分类：
   $$\mathcal{L}_{\text{BC}}(\theta) = -\frac{1}{B}\sum_{i=1}^B \log \pi_\theta(a_i \mid s_i)$$
2. **保守 Q 学习（CQL）**：在标准离线 Bellman 误差基础上，增加压低所有动作 Q 值、抬高数据集中真实动作 Q 值的保守正则项：
   $$\mathcal{L}_{\text{CQL}}(\theta) = \mathcal{L}_{\text{TD}}(\theta) + \alpha \cdot \mathbb{E}_{(s,a) \sim \mathcal{D}}\Big[\log \sum_{a'} \exp\big(Q_\theta(s, a')\big) - Q_\theta(s, a)\Big]$$

---

## 3. 课堂任务（共 2 处 `# TODO`，约 12 行代码）

打开 [`lab06_bc_cql.ipynb`](lab06_bc_cql.ipynb)：
1. 在 `train_bc()` 中补全交叉熵损失与反向传播（约 6 行）。
2. 在 `train_offline_q()` 中补全 **CQL 保守惩罚项** `cql_loss`（约 4 行），使 `cql_alpha=0.0` 对应纯离线 DQN、`cql_alpha>0` 对应 CQL。
3. 运行最后一个单元格，对比 BC 数据量与离线 DQN vs CQL 的 Q 值和得分。

---

## 4. 当堂验收标准

- BC 在使用足量专家数据时测试得分 ≥ 400，且明显高于极少样本（分布偏移组）；
- 在次优混合离线数据上，CQL 的估计 Q 值明显比纯离线 DQN 更保守稳定，且测试得分显著高于纯离线 DQN；
- 自动保存 `outputs/<学号>_<姓名>_Lab06.png`。

---

## 5. 课后实验报告思考题

1. 为什么在“专家轨迹很少”时，BC 的验证集分类准确率可能已经不低，但放到真实环境里跑几步就迅速失败？（请结合第 10 讲的级联误差 / 分布偏移解释）
2. 结合 CQL 损失函数中的 `logsumexp(Q) - Q(s, a)`，解释它为什么能有效抑制离线强化学习中的 OOD（分布外）动作 Q 值过估计。
