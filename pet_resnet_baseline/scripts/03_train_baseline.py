"""步骤 3：标准 ResNet 整图分类基线模型训练（对应研究目标 2）.

训练规范（统一基准线）：
  - 默认骨干网络：ImageNet 预训练 ResNet-50（可选 resnet18/34/50/101）。
  - 优化策略：AdamW + 差分学习率（backbone_lr=1e-4, head_lr=1e-3）+ CosineAnnealingLR。
  - 损失函数：标准交叉熵损失（CrossEntropyLoss，不加额外细粒度模块，确保纯净基线）。
  - 混合精度：CUDA 自动启用 AMP 加速训练，显存更省。
  - 产物输出：最佳验证集权重 resnet50_baseline_best.pth、训练日志与曲线图。
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CHECKPOINT_DIR,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    FIGURES_DIR,
    METRICS_DIR,
    SPLITS_DIR,
    ensure_dirs,
)
from src.dataset import build_dataloaders  # noqa: E402
from src.model import ResNetPetBaseline  # noqa: E402
from src.utils import (  # noqa: E402
    compute_topk_accuracy,
    get_default_num_workers,
    get_device,
    load_json,
    save_json,
    seed_everything,
    setup_matplotlib_fonts,
)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0

    use_amp = scaler is not None and device.type == "cuda"
    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bs = images.size(0)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        acc = compute_topk_accuracy(logits, labels, topk=(1, 5))
        total_loss += loss.item() * bs
        total_top1 += acc[1] * bs
        total_top5 += acc[5] * bs
        total_samples += bs

    return {
        "loss": total_loss / max(total_samples, 1),
        "top1": total_top1 / max(total_samples, 1),
        "top5": total_top5 / max(total_samples, 1),
    }


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0

    for images, labels in tqdm(loader, desc="Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bs = images.size(0)

        logits = model(images)
        loss = criterion(logits, labels)
        acc = compute_topk_accuracy(logits, labels, topk=(1, 5))

        total_loss += loss.item() * bs
        total_top1 += acc[1] * bs
        total_top5 += acc[5] * bs
        total_samples += bs

    return {
        "loss": total_loss / max(total_samples, 1),
        "top1": total_top1 / max(total_samples, 1),
        "top5": total_top5 / max(total_samples, 1),
    }


def plot_training_curves(history: List[Dict], save_path: Path, arch: str) -> None:
    setup_matplotlib_fonts()
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_acc = [h["train_top1"] for h in history]
    va_acc = [h["val_top1"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
    axes[0].plot(epochs, tr_loss, marker="o", markersize=3, label="Train Loss", color="#2B6CB0")
    axes[0].plot(epochs, va_loss, marker="s", markersize=3, label="Val Loss", color="#DD6B20")
    axes[0].set_title(f"{arch.upper()} Baseline 训练与验证损失曲线")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.4)

    axes[1].plot(epochs, tr_acc, marker="o", markersize=3, label="Train Top-1", color="#2B6CB0")
    axes[1].plot(epochs, va_acc, marker="s", markersize=3, label="Val Top-1", color="#38A169")
    axes[1].set_title(f"{arch.upper()} Baseline 训练与验证准确率曲线")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 Accuracy (%)")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练标准 ResNet 整图分类基线模型")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--arch", type=str, default="resnet50", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数（GPU 建议 20 轮，约 5~10 分钟）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=6, help="验证集 Top-1 连续不提升早停轮数")
    parser.add_argument("--num-workers", type=int, default=get_default_num_workers())
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-pretrained", action="store_true", help="仅用于离线测试，正式实验请勿开启")
    parser.add_argument("--no-amp", action="store_true", help="关闭混合精度训练")
    args = parser.parse_args()

    ensure_dirs()
    seed_everything(args.seed)
    device = get_device()
    print(f"[Baseline训练] 设备: {device} | 骨干: {args.arch} | Epochs: {args.epochs} | Batch: {args.batch_size}")

    label_map = load_json(args.splits_dir / "label_map.json")
    num_classes = int(label_map["num_classes"])

    loaders, datasets = build_dataloaders(
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"样本数 -> Train: {len(datasets['train'])}, Val: {len(datasets['val'])}, Test: {len(datasets['test'])}")

    model = ResNetPetBaseline(
        arch=args.arch,
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.get_param_groups(
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
        )
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and not args.no_amp) else None

    best_val_top1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    history: List[Dict] = []

    best_ckpt_path = CHECKPOINT_DIR / f"{args.arch}_baseline_best.pth"
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_stats = train_one_epoch(model, loaders["train"], criterion, optimizer, device, scaler)
        va_stats = evaluate_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": round(tr_stats["loss"], 4),
            "train_top1": round(tr_stats["top1"], 2),
            "train_top5": round(tr_stats["top5"], 2),
            "val_loss": round(va_stats["loss"], 4),
            "val_top1": round(va_stats["top1"], 2),
            "val_top5": round(va_stats["top5"], 2),
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
            "epoch_sec": round(elapsed, 2),
        }
        history.append(record)

        marker = ""
        if va_stats["top1"] > best_val_top1:
            best_val_top1 = va_stats["top1"]
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(
                {
                    "arch": args.arch,
                    "num_classes": num_classes,
                    "dropout": args.dropout,
                    "image_size": args.image_size,
                    "seed": args.seed,
                    "best_epoch": best_epoch,
                    "best_val_top1": round(best_val_top1, 4),
                    "best_val_top5": round(va_stats["top5"], 4),
                    "label_map": label_map,
                    "model_state_dict": model.state_dict(),
                    "train_args": {k: str(v) for k, v in vars(args).items()},
                },
                best_ckpt_path,
            )
            marker = "  <-- Best"
        else:
            no_improve_epochs += 1

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {tr_stats['loss']:.4f} | Top1: {tr_stats['top1']:.2f}% | "
            f"Val Loss: {va_stats['loss']:.4f} | Top1: {va_stats['top1']:.2f}% | Top5: {va_stats['top5']:.2f}% "
            f"({elapsed:.1f}s){marker}"
        )

        if no_improve_epochs >= args.patience:
            print(f"[早停触发] 验证集 Top-1 连续 {args.patience} 轮未提升，提前结束训练。")
            break

    total_min = (time.time() - t_start) / 60.0
    save_json(
        {
            "arch": args.arch,
            "best_epoch": best_epoch,
            "best_val_top1": round(best_val_top1, 4),
            "total_time_min": round(total_min, 2),
            "checkpoint_path": str(best_ckpt_path),
            "history": history,
        },
        METRICS_DIR / f"{args.arch}_train_history.json",
    )
    plot_training_curves(history, FIGURES_DIR / f"03_{args.arch}_training_curves.png", args.arch)

    print(f"\n=== Baseline 训练完成 ({total_min:.2f} min) ===")
    print(f"最佳 Epoch: {best_epoch} | 最佳 Val Top-1: {best_val_top1:.2f}%")
    print(f"权重已保存: {best_ckpt_path}")


if __name__ == "__main__":
    main()
