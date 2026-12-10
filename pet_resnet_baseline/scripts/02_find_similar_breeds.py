"""步骤 2：外观相似品种识别与先验相似类清单生成（对应研究目标 1）.

方法说明：
  在训练微调前，使用 ImageNet 预训练 ResNet-50（冻结权重）提取所有 train+val 图像的全局视觉特征，
  计算 37 个品种类中心（L2 归一化原型向量）之间的两两余弦相似度，找出外观最接近的品种对，
  并与领域先验视觉相似组交叉验证，输出预训练阶段的「外观相似类清单」与相似度热力图。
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
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    FIGURES_DIR,
    PRIOR_SIMILAR_GROUPS,
    SIMILAR_DIR,
    SPLITS_DIR,
    ensure_dirs,
)
from src.dataset import PetSplitDataset, get_transforms  # noqa: E402
from src.model import ResNetPetBaseline  # noqa: E402
from src.utils import (  # noqa: E402
    get_default_num_workers,
    get_device,
    load_json,
    save_json,
    seed_everything,
    setup_matplotlib_fonts,
)


def find_prior_group_tag(breed_a: str, breed_b: str) -> str:
    """检查两个品种是否同属领域先验相似组."""
    for group_name, members in PRIOR_SIMILAR_GROUPS.items():
        if breed_a in members and breed_b in members:
            return group_name
    return ""


def plot_similarity_heatmap(
    sim_matrix: np.ndarray,
    breed_names: List[str],
    save_path: Path,
) -> None:
    """绘制 37x37 品种原型余弦相似度热力图."""
    setup_matplotlib_fonts()
    fig, ax = plt.subplots(figsize=(14, 12), dpi=200)
    im = ax.imshow(sim_matrix, cmap="YlOrRd", vmin=0.3, vmax=1.0)
    ax.set_xticks(np.arange(len(breed_names)))
    ax.set_yticks(np.arange(len(breed_names)))
    ax.set_xticklabels(breed_names, rotation=65, ha="right", fontsize=7.5)
    ax.set_yticklabels(breed_names, fontsize=7.5)
    ax.set_title("预训练 ResNet-50 品种视觉特征原型余弦相似度矩阵（37×37）", fontsize=13, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="基于预训练视觉特征识别外观相似宠物品种")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=SIMILAR_DIR)
    parser.add_argument("--arch", type=str, default="resnet50", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=20, help="输出前 K 对最相似品种")
    parser.add_argument("--num-workers", type=int, default=get_default_num_workers())
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-pretrained", action="store_true", help="仅用于离线测试，正式实验请勿开启")
    args = parser.parse_args()

    ensure_dirs()
    seed_everything(args.seed)
    device = get_device()
    print(f"[相似度分析] 使用设备: {device}, 骨干网络: {args.arch}")

    label_map = load_json(args.splits_dir / "label_map.json")
    num_classes = int(label_map["num_classes"])
    id_to_breed: Dict[int, str] = {int(k): v for k, v in label_map["id_to_breed"].items()}
    id_to_species: Dict[int, str] = {int(k): v for k, v in label_map["id_to_species"].items()}
    breed_names = [id_to_breed[i] for i in range(num_classes)]

    eval_tf = get_transforms(image_size=DEFAULT_IMAGE_SIZE, is_train=False)
    train_ds = PetSplitDataset(args.splits_dir / "train.csv", transform=eval_tf)
    val_ds = PetSplitDataset(args.splits_dir / "val.csv", transform=eval_tf)
    combined_ds = ConcatDataset([train_ds, val_ds])
    loader = DataLoader(
        combined_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = ResNetPetBaseline(arch=args.arch, num_classes=num_classes, pretrained=not args.no_pretrained).to(device)
    model.eval()

    all_feats = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="提取预训练视觉特征"):
            images = images.to(device, non_blocking=True)
            feats = model.extract_features(images)
            feats = F.normalize(feats, p=2, dim=1)
            all_feats.append(feats.cpu().numpy())
            all_labels.append(labels.numpy())

    all_feats_np = np.concatenate(all_feats, axis=0)
    all_labels_np = np.concatenate(all_labels, axis=0)

    # 计算每个品种的 L2 归一化特征中心（原型）
    prototypes = np.zeros((num_classes, all_feats_np.shape[1]), dtype=np.float32)
    for c in range(num_classes):
        mask = all_labels_np == c
        if mask.sum() > 0:
            proto = all_feats_np[mask].mean(axis=0)
            norm = np.linalg.norm(proto) + 1e-12
            prototypes[c] = proto / norm

    sim_matrix = prototypes @ prototypes.T
    sim_df = pd.DataFrame(sim_matrix, index=breed_names, columns=breed_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sim_df.to_csv(args.output_dir / "pretrain_cosine_similarity_matrix.csv", encoding="utf-8-sig")

    # 提取上三角（不含对角线）的所有品种对并按余弦相似度降序排列
    pairs = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            ba, bb = id_to_breed[i], id_to_breed[j]
            sa, sb = id_to_species[i], id_to_species[j]
            pairs.append(
                {
                    "rank": 0,
                    "breed_a": ba,
                    "breed_b": bb,
                    "label_a": i,
                    "label_b": j,
                    "species_pair": f"{sa}-{sb}",
                    "same_species": sa == sb,
                    "pretrain_cosine_sim": round(float(sim_matrix[i, j]), 4),
                    "prior_group": find_prior_group_tag(ba, bb),
                }
            )

    pairs_df = pd.DataFrame(pairs).sort_values("pretrain_cosine_sim", ascending=False).reset_index(drop=True)
    pairs_df["rank"] = np.arange(1, len(pairs_df) + 1)

    pairs_df.to_csv(args.output_dir / "pretrain_all_breed_pairs.csv", index=False, encoding="utf-8-sig")
    top_df = pairs_df.head(args.top_k)
    top_df.to_csv(args.output_dir / "pretrain_similar_breeds_top.csv", index=False, encoding="utf-8-sig")

    # 保存先验视觉相似组参考清单
    save_json(
        {
            "arch": args.arch,
            "top_k": args.top_k,
            "prior_similar_groups": PRIOR_SIMILAR_GROUPS,
            "top_similar_pairs": top_df.to_dict(orient="records"),
        },
        args.output_dir / "pretrain_similar_summary.json",
    )

    plot_similarity_heatmap(sim_matrix, breed_names, FIGURES_DIR / "02_pretrain_similarity_heatmap.png")

    print(f"\n=== 预训练外观相似品种 Top-{min(10, len(top_df))} ===")
    for _, r in top_df.head(10).iterrows():
        tag = f" | 先验组: {r['prior_group']}" if r["prior_group"] else ""
        print(f"  #{int(r['rank']):02d} {r['breed_a']} <-> {r['breed_b']} "
              f"(余弦相似度={r['pretrain_cosine_sim']:.4f}, {r['species_pair']}){tag}")
    print(f"已保存至: {args.output_dir}")


if __name__ == "__main__":
    main()
