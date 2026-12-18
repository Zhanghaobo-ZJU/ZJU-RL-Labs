# 教师与助教参考实现（Solutions）

本目录存放 7 次平时实验的完整参考脚本（`lab01_solution.py` – `lab07_solution.py`），可用于：
1. 课前一键运行校验所有实验代码的正确性与耗时；
2. 课后向学生公开参考实现；
3. 核对学生当堂提交的结果图与达标指标。

> **授课提示**：如需在开课前仅向学生分发挖空版题目，直接打包分发 `labs/` 目录与 `utils/` 目录即可，无需包含本目录。

## 一键批量验证全部 7 次实验

```bash
# 在仓库根目录运行（纯 CPU 全部跑完约 2–3 分钟）
for f in solutions/lab0*_solution.py; do
    echo ">>> Running $f"
    python "$f"
done
```
