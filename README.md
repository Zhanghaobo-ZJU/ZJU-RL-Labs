# ZJU-RL-Labs：强化学习实验课（CSE2200M）

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

本仓库为浙江大学控制科学与工程学院本科专业课 **《强化学习》（CSE2200M，面向具身智能专业）** 的配套开源实验课程代码库。

课程围绕 **8 周（7 次平时实验 + 1 次大作业与答辩汇报）** 设计，所有实验均以 **“低算力（普通笔记本纯 CPU 2 秒–40 秒跑通）、高可视化、课堂 1 小时内完成核心算法并当堂提交结果”** 为目标，紧扣课堂理论讲义并参考了 [《动手学强化学习》（Hands-on-RL）](https://github.com/boyu-ai/Hands-on-RL) 等优秀开源教学项目。

---

## 课程考核与时间安排

- **无笔试**，总评由以下部分组成：
  - **7 次平时实验课小作业（35%，每次 5%）**：第 1–7 周，课堂 1 小时内完成核心 `# TODO` 填空并当堂提交自动生成的结果图，课后完善实验报告。
  - **1 次课程大作业（25%）+ 第 8 周答辩展示（25%）**：探索创新导向，产出 **4+ 页 mini paper + 代码附件**，详见 [`final_project/README.md`](final_project/README.md)。
  - **出勤（15%）**。

### 8 周理论与实验对照表

| 周次 | 对应理论课主题 | 实验目录 | 核心算法 / 实验内容 | 预估 CPU 运行耗时 | 当堂提交结果 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **第 1 周** | 1-强化学习简介 & 探索与利用 | [`labs/lab01_bandit`](labs/lab01_bandit) | 多臂老虎机：`ε-greedy`、`UCB`、`Thompson Sampling` | < 2 秒 | `Lab01` Regret 对比曲线图 |
| **第 2 周** | 2-马尔可夫决策过程<br>3-值函数估计 | [`labs/lab02_mdp_dp_td`](labs/lab02_mdp_dp_td) | 4×4 `FrozenLake`：价值迭代（VI）+ MC vs TD(0) 值估计 | < 2 秒 | `Lab02` 策略箭头图 + MC/TD 误差曲线 |
| **第 3 周** | 4-无模型控制<br>5-规划与学习 | [`labs/lab03_sarsa_qlearning_dynaq`](labs/lab03_sarsa_qlearning_dynaq) | 4×12 `CliffWalking`：SARSA、Q-Learning 与 Dyna-Q 规划加速 | < 3 秒 | `Lab03` 路径对比图 + Dyna-Q 收敛曲线 |
| **第 4 周** | 6-近似逼近方法<br>7-深度强化学习价值方法 | [`labs/lab04_dqn`](labs/lab04_dqn) | `CartPole-v1`：DQN（经验回放 + 目标网络）与 Double DQN | ~30 秒 | `Lab04` DQN vs Double DQN 回报与 Q 值图 |
| **第 5 周** | 8-深度强化学习策略方法<br>9-基于模型的深度强化学习 | [`labs/lab05_ppo_mpc`](labs/lab05_ppo_mpc) | `CartPole-v1` 极简 PPO-Clip + `Pendulum-v1` 打靶法 MPC | ~35 秒 | `Lab05` PPO 曲线 + MPC 倒立摆控制图 |
| **第 6 周** | 10-模仿学习<br>11-离线强化学习 | [`labs/lab06_bc_cql`](labs/lab06_bc_cql) | 静态数据集：行为克隆（BC）分布偏移 + 保守 Q 学习（CQL） | ~20 秒 | `Lab06` BC 数据量对比 + DQN vs CQL 图 |
| **第 7 周** | 12-参数化行动空间<br>13-目标导向的强化学习 | [`labs/lab07_goal_her`](labs/lab07_goal_her) | 极简 2D 稀疏奖励寻点：DQN + 事后经验回放（HER） | ~30 秒 | `Lab07` 有无 HER 成功率对比 + 轨迹图 |
| **第 8 周** | 14-多智能体强化学习 | [`final_project`](final_project) | **大作业答辩展示**（4+ 页 mini paper + 代码汇报） | — | Mini Paper + PPT 答辩 |

---

## 环境配置（5 分钟极速配通）

全部 7 次实验仅依赖纯 Python 生态中的 5 个常见库，无需安装 MuJoCo、Atari ROM 或 Box2D，Windows / macOS / Linux 均可直接运行。

### 1. 创建虚拟环境并安装依赖

```bash
# 推荐使用 conda 创建独立环境（Python 3.9–3.12 均可）
conda create -n zju-rl python=3.10 -y
conda activate zju-rl

# 安装依赖（国内网络可加 -i https://pypi.tuna.tsinghua.edu.cn/simple）
pip install -r requirements.txt
```

> 仅使用笔记本 CPU 即可流畅跑完所有实验；若电脑配有 NVIDIA 显卡（如 RTX 3060），也可按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装对应 CUDA 版本，代码会自动检测并加速。

### 2. 运行环境自检脚本

```bash
python check_env.py
```

看到 `ALL CHECKS PASSED` 即说明环境配置成功！

---

## 仓库目录结构

```text
ZJU-RL-Labs/
├── README.md                              # 本说明文档
├── requirements.txt                       # 极简依赖清单
├── check_env.py                           # 一键环境自检脚本
├── utils/
│   └── rl_utils.py                        # 公共绘图、随机种子与当堂结果导出工具
├── labs/                                  # 7 次学生实验包（含实验指导书与挖空版 Notebook）
│   ├── lab01_bandit/
│   ├── lab02_mdp_dp_td/
│   ├── lab03_sarsa_qlearning_dynaq/
│   ├── lab04_dqn/
│   ├── lab05_ppo_mpc/
│   ├── lab06_bc_cql/                      # 内含预生成轻量离线数据集 cartpole_offline_data.npz
│   └── lab07_goal_her/
├── solutions/                             # 教师/助教参考实现（可一键运行验证）
├── report_template/
│   └── lab_report_template.md             # 统一实验报告模板（简洁版）
└── final_project/
    ├── README.md                          # 第 8 周大作业指南、选题参考与评分标准
    └── mini_paper_template.md             # 4+ 页 mini paper 结构模板
```

---

## 实验课操作与提交流程

1. **课堂前 10 分钟**：跟随老师/助教快速浏览本次实验指导书（`labs/lab0X_.../README.md`）中的公式与 `# TODO` 位置。
2. **课堂 10–50 分钟**：打开对应的 `.ipynb` 文件，填写开头处的 `STUDENT_ID` 与 `STUDENT_NAME`，完成标注为 `# TODO` 的核心代码（每次仅 10~20 行）并运行。
3. **当堂提交（50–60 分钟）**：运行 Notebook 最后一个单元格，自动校验指标并导出 `outputs/学号_姓名_Lab0X.png`，将**结果图 + 运行后的 `.ipynb`** 提交至教学平台即可下课。
4. **课后提交实验报告**：结合课堂跑出的结果图，完成指导书末尾的 2~3 道思考题或超参小对比，按 [`report_template/lab_report_template.md`](report_template/lab_report_template.md) 整理成 PDF 提交。

---

## 参考资料与致谢

- Richard S. Sutton & Andrew G. Barto, [*Reinforcement Learning: An Introduction (2nd Edition)*](http://incompleteideas.net/book/RLbook2020.pdf)
- 张伟楠、沈键、俞勇，《动手学强化学习》（[hrl.boyuai.com](https://hrl.boyuai.com/) / [boyu-ai/Hands-on-RL](https://github.com/boyu-ai/Hands-on-RL)）
- UCL David Silver RL Course & UC Berkeley CS285 Deep RL Course

## License

本项目采用 [MIT License](LICENSE) 开源，欢迎高校师生与强化学习初学者自由使用和改进。
