"""步骤 5：ResNet Baseline 视觉特征提取与 t-SNE 嵌入空间可视化（对应研究目标 2）.

产物：
  1. outputs/features/{arch}_baseline_features.npz : 包含 train/val/test 的 2048 维特征、logits、标签与 image_id
  2. outputs/features/{arch}_class_prototypes.npz  : 37 个品种的类中心特征向量（供 2 号度量学习/特征距离分析对照）
  3. outputs/figures/05_tsne_hard_breeds.png       : 困难/易混淆品种在基线特征空间中的 t-SNE 分布图
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CHECKPOINT_DIR,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    FEATURES_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    SPLITS_DIR,
    ensure_dirs,
)
from src.dataset import PetSplitDataset, get_transforms  # noqa: E402
from src.model import load_baseline_checkpoint  # noqa: E402
from src.utils import (  # noqa: E402
    get_default_num_workers,
    get_device,
    load_json,
    seed_everything,
    setup_matplotlib_fonts,
)


@torch.no_grad()
def extract_split_features(model, loader, device):
    feats_list = []
    logits_list = []
    labels_list = []
    ids_list = []

    for images, labels, meta in tqdm(loader, desc="提取特征", leave=False):
        images = images.to(device, non_blocking=True)
        logits, feats = model(images, return_features=True)
        feats_list.append(feats.cpu().numpy())
        logits_list.append(logits.cpu().numpy())
        labels_list.append(labels.numpy())
        ids_list.extend(list(meta["image_id"]))

    return (
        np.concatenate(feats_list, axis=0).astype(np.float32),
        np.concatenate(logits_list, axis=0).astype(np.float32),
        np.concatenate(labels_list, axis=0).astype(np.int64),
        np.array(ids_list),
    )


def plot_tsne_hard_breeds(
    test_feats: np.ndarray,
    test_labels: np.ndarray,
    id_to_breed: Dict[int, str],
    hard_label_ids: List[int],
    save_path: Path,
    seed: int = 42,
) -> None:
    setup_matplotlib_fonts()
    mask = np.isin(test_labels, hard_label_ids)
    sub_feats = test_feats[mask]
    sub_labels = test_labels[mask]
    if len(sub_feats) < 10:
        return

    # L2 归一化后运行 t-SNE
    norms = np.linalg.norm(sub_feats, axis=1, keepdims=True) + 1e-12
    sub_feats_norm = sub_feats / norms
    perplexity = min(30, max(5, len(sub_feats_norm) // 4))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca", learning_rate="auto")
    emb = tsne.fit_transform(sub_feats_norm)

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9.5, 7.5), dpi=200)
    for idx, lid in enumerate(hard_label_ids):
        cls_mask = sub_labels == lid
        if cls_mask.sum() == 0:
            continue
        ax.scatter(
            emb[cls_mask, 0],
            emb[cls_mask, 1],
            s=28,
            alpha=0.82,
            color=cmap(idx % 10),
            label=id_to_breed[lid],
        )

    ax.set_title("ResNet Baseline 测试集困难/易混淆品种视觉特征 t-SNE 可视化")
    ax.set_xlabel("t-SNE Dim 1")
    ax.set_ylabel("t-SNE Dim 2")
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    ax.grid(linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="提取 ResNet Baseline 视觉特征并绘制 t-SNE")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "resnet50_baseline_best.pth")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=get_default_num_workers())
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    ensure_dirs()
    seed_everything(args.seed)
    device = get_device()
    model, ckpt = load_baseline_checkpoint(args.checkpoint, device=device)
    arch = ckpt.get("arch", "resnet50")
    image_size = int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE))

    label_map = load_json(args.splits_dir / "label_map.json")
    num_classes = int(label_map["num_classes"])
    id_to_breed: Dict[int, str] = {int(k): v for k, v in label_map["id_to_breed"].items()}

    eval_tf = get_transforms(image_size=image_size, is_train=False)
    save_dict = {}

    for split_name in ["train", "val", "test"]:
        ds = PetSplitDataset(args.splits_dir / f"{split_name}.csv", transform=eval_tf, return_meta=True)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        print(f"[特征提取] 正在提取 {split_name} 集特征 ({len(ds)} 张)...")
        feats, logits, labels, ids = extract_split_features(model, loader, device)
        save_dict[f"{split_name}_features"] = feats
        save_dict[f"{split_name}_logits"] = logits
        save_dict[f"{split_name}_labels"] = labels
        save_dict[f"{split_name}_image_ids"] = ids

    feat_path = FEATURES_DIR / f"{arch}_baseline_features.npz"
    np.savez_compressed(feat_path, **save_dict)

    # 计算训练集类原型（L2 归一化）
    tr_feats = save_dict["train_features"]
    tr_labels = save_dict["train_labels"]
    prototypes = np.zeros((num_classes, tr_feats.shape[1]), dtype=np.float32)
    for c in range(num_classes):
        mask = tr_labels == c
        if mask.sum() > 0:
            p = tr_feats[mask].mean(axis=0)
            prototypes[c] = p / (np.linalg.norm(p) + 1e-12)
    proto_path = FEATURES_DIR / f"{arch}_class_prototypes.npz"
    np.savez_compressed(proto_path, prototypes=prototypes, labels=np.arange(num_classes))

    # 自动选取 F1 最低的 8 个困难品种做 t-SNE 可视化
    per_class_path = METRICS_DIR / "per_class_metrics.csv"
    if per_class_path.exists():
        pc_df = pd.read_csv(per_class_path).sort_values("f1_score", ascending=True)
        hard_ids = pc_df["label"].head(min(8, num_classes)).astype(int).tolist()
    else:
        hard_ids = list(range(min(8, num_classes)))

    plot_tsne_hard_breeds(
        save_dict["test_features"],
        save_dict["test_labels"],
        id_to_breed,
        hard_ids,
        FIGURES_DIR / f"05_{arch}_tsne_hard_breeds.png",
        seed=args.seed,
    )

    print("\n=== 视觉特征提取完成 ===")
    print(f"特征维度: {tr_feats.shape[1]} | 特征文件: {feat_path}")
    print(f"类原型文件: {proto_path}")


if __name__ == "__main__":
    main()
