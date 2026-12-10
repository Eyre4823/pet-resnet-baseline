"""通用工具：随机种子、设备检测、JSON读写、绘图字体与指标辅助函数."""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import matplotlib
import numpy as np
import torch

# 无头模式兼容服务器/批处理保存高清图片
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def seed_everything(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证全组实验可复现."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    """自动选择计算设备（优先 CUDA GPU，其次 MPS，最后 CPU）."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_default_num_workers() -> int:
    """Windows 下多进程 DataLoader 容易引发 pickle/内存问题，默认返回 0；Linux 默认 4."""
    return 0 if os.name == "nt" else 4


def setup_matplotlib_fonts() -> None:
    """配置中文字体（优先适配 Windows 微软雅黑/黑体及常见 Linux 字体）."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def save_json(data: Any, path: Path) -> None:
    """以 UTF-8 格式化保存 JSON 文件."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    """读取 UTF-8 JSON 文件."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, topk=(1, 5)) -> Dict[int, float]:
    """计算 Top-K 准确率（返回百分比 0~100）."""
    with torch.no_grad():
        maxk = min(max(topk), logits.size(1))
        batch_size = targets.size(0)
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        results: Dict[int, float] = {}
        for k in topk:
            k_eff = min(k, logits.size(1))
            correct_k = correct[:k_eff].reshape(-1).float().sum(0).item()
            results[k] = correct_k * 100.0 / max(batch_size, 1)
        return results
