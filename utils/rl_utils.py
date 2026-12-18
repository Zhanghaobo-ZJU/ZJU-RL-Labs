"""ZJU-RL-Labs 公共工具函数：随机种子、曲线平滑、绘图配置与当堂结果导出。"""
from pathlib import Path
import random
import numpy as np


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """自动选择可用设备（默认 CPU 已足够在 1 分钟内跑完所有实验）。"""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def moving_average(values, window: int = 15) -> np.ndarray:
    """对一维序列做滑动平均，用于平滑强化学习训练曲线。"""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window or window <= 1:
        return arr
    kernel = np.ones(window, dtype=np.float64) / window
    # 边界使用反射填充避免曲线首尾掉崖
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def configure_matplotlib() -> None:
    """统一配置清晰、美观且兼容跨平台字体的 Matplotlib 样式。"""
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def save_lab_figure(
    fig,
    lab_tag: str,
    student_id: str = "00000000",
    student_name: str = "Student",
    summary_text: str = "",
    output_dir: str = "outputs",
) -> Path:
    """在图片底部加上学号/姓名与关键指标水印并保存为当堂提交图片。"""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_id = str(student_id).strip().replace(" ", "_") or "00000000"
    safe_name = str(student_name).strip().replace(" ", "_") or "Student"
    footer = f"{lab_tag} | ID: {safe_id} | Name: {safe_name}"
    if summary_text:
        footer += f" | {summary_text}"
    fig.text(
        0.5,
        0.005,
        footer,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#444444",
    )
    file_path = out_path / f"{safe_id}_{safe_name}_{lab_tag}.png"
    fig.savefig(file_path, bbox_inches="tight")
    print(f"[SAVED] 当堂提交结果图已保存至: {file_path.resolve()}")
    return file_path
