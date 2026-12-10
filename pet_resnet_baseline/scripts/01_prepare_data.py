"""步骤 1：Oxford-IIIT Pet 数据集下载、清洗检查与统一分层划分（对应研究目标 1）.

功能：
  1. 自动通过 torchvision 下载 Oxford-IIIT Pet 数据集（若 data/raw 下已存在则直接复用）。
  2. 逐张校验图像完整性（剔除损坏图像，统计色彩模式、分辨率与尺寸分布）。
  3. 严格保留官方 test 集作为全组统一测试集，将官方 trainval 按 80/20 分层抽样划分为 train 与 val。
  4. 导出统一划分表（train.csv / val.csv / test.csv）、类别映射（label_map.json）、清洗日志与分布图。
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CAT_BREEDS,
    DATA_RAW_DIR,
    DEFAULT_SEED,
    FIGURES_DIR,
    SPLITS_DIR,
    ensure_dirs,
)
from src.utils import save_json, seed_everything, setup_matplotlib_fonts  # noqa: E402


def parse_breed_from_filename(img_path: Path) -> str:
    """从 Oxford-IIIT Pet 图像文件名解析品种名，如 'Abyssinian_100.jpg' -> 'Abyssinian'."""
    stem = img_path.stem
    parts = stem.split("_")
    if len(parts) < 2:
        return stem
    return "_".join(parts[:-1])


def inspect_and_collect_split(
    dataset: OxfordIIITPet,
    split_name: str,
    root_dir: Path,
) -> Tuple[List[Dict], List[Dict]]:
    """逐张校验图像并收集元数据与清洗记录."""
    valid_records: List[Dict] = []
    corrupted_records: List[Dict] = []

    images = dataset._images
    labels = dataset._labels
    classes = dataset.classes

    for idx, (img_path, label) in enumerate(
        tqdm(zip(images, labels), total=len(images), desc=f"校验 {split_name} 图像")
    ):
        img_path = Path(img_path)
        breed = parse_breed_from_filename(img_path)
        class_name = classes[label]
        species = "cat" if breed in CAT_BREEDS else "dog"

        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                width, height = im.size
                mode = im.mode
                # 测试转换为 RGB 是否正常
                _ = im.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            corrupted_records.append(
                {
                    "split": split_name,
                    "image_id": img_path.stem,
                    "path": str(img_path),
                    "breed": breed,
                    "error": str(exc),
                }
            )
            continue

        try:
            rel_path = img_path.resolve().relative_to(root_dir.resolve()).as_posix()
        except ValueError:
            rel_path = img_path.resolve().as_posix()

        valid_records.append(
            {
                "image_id": img_path.stem,
                "rel_path": rel_path,
                "breed": breed,
                "class_name": class_name,
                "label": int(label),
                "species": species,
                "width": int(width),
                "height": int(height),
                "aspect_ratio": round(width / max(height, 1), 4),
                "color_mode": mode,
                "official_split": split_name,
            }
        )

    return valid_records, corrupted_records


def plot_class_distribution(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """绘制 37 个品种在 train/val/test 中的样本数量分布图."""
    setup_matplotlib_fonts()
    breeds = sorted(train_df["breed"].unique())
    train_counts = [int((train_df["breed"] == b).sum()) for b in breeds]
    val_counts = [int((val_df["breed"] == b).sum()) for b in breeds]
    test_counts = [int((test_df["breed"] == b).sum()) for b in breeds]

    x = np.arange(len(breeds))
    fig, ax = plt.subplots(figsize=(15, 6), dpi=200)
    ax.bar(x, train_counts, label="Train (80% of trainval)", color="#2B6CB0")
    ax.bar(x, val_counts, bottom=train_counts, label="Val (20% of trainval)", color="#63B3ED")
    ax.bar(
        x,
        test_counts,
        bottom=np.array(train_counts) + np.array(val_counts),
        label="Test (Official)",
        color="#ED8936",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(breeds, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("样本数量 (张)")
    ax.set_title("Oxford-IIIT Pet 37 个品种数据集划分分布")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载、清洗并划分 Oxford-IIIT Pet 数据集")
    parser.add_argument("--data-dir", type=Path, default=DATA_RAW_DIR, help="原始数据集存放目录")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR, help="划分 CSV 输出目录")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="从官方 trainval 划分验证集的比例")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="固定随机种子")
    parser.add_argument("--no-download", action="store_true", help="禁止联网下载（仅使用本地已有数据）")
    args = parser.parse_args()

    ensure_dirs()
    seed_everything(args.seed)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)

    download = not args.no_download
    print(f"[1/4] 加载 Oxford-IIIT Pet 数据集 (目录: {args.data_dir}, download={download})...")
    trainval_ds = OxfordIIITPet(root=str(args.data_dir), split="trainval", target_types="category", download=download)
    test_ds = OxfordIIITPet(root=str(args.data_dir), split="test", target_types="category", download=download)

    print("[2/4] 执行图像完整性清洗与元数据统计...")
    trainval_records, corrupted_tv = inspect_and_collect_split(trainval_ds, "trainval", PROJECT_ROOT)
    test_records, corrupted_test = inspect_and_collect_split(test_ds, "test", PROJECT_ROOT)
    corrupted_all = corrupted_tv + corrupted_test

    tv_df = pd.DataFrame(trainval_records)
    test_df = pd.DataFrame(test_records)

    # 去重保护（按 image_id）
    tv_df = tv_df.drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    test_df = test_df.drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    # 检查 trainval 与 test 是否存在泄露
    overlap_ids = set(tv_df["image_id"]).intersection(set(test_df["image_id"]))
    if overlap_ids:
        print(f"[警告] 发现 {len(overlap_ids)} 个重叠 image_id，将从 trainval 中移除以防止数据泄露。")
        tv_df = tv_df[~tv_df["image_id"].isin(overlap_ids)].reset_index(drop=True)

    print(f"[3/4] 按类别分层划分 train ({1 - args.val_ratio:.0%}) / val ({args.val_ratio:.0%})，seed={args.seed}...")
    train_df, val_df = train_test_split(
        tv_df,
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=tv_df["label"],
    )
    train_df = train_df.sort_values(["label", "image_id"]).reset_index(drop=True)
    val_df = val_df.sort_values(["label", "image_id"]).reset_index(drop=True)
    test_df = test_df.sort_values(["label", "image_id"]).reset_index(drop=True)

    # 导出统一划分 CSV
    train_df.to_csv(args.splits_dir / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(args.splits_dir / "val.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(args.splits_dir / "test.csv", index=False, encoding="utf-8-sig")

    if corrupted_all:
        pd.DataFrame(corrupted_all).to_csv(
            args.splits_dir / "corrupted_images.csv", index=False, encoding="utf-8-sig"
        )

    # 导出类别映射表（统一 id -> breed / species）
    label_rows = (
        pd.concat([train_df, val_df, test_df], ignore_index=True)[["label", "breed", "class_name", "species"]]
        .drop_duplicates(subset=["label"])
        .sort_values("label")
    )
    label_map = {
        "num_classes": int(len(label_rows)),
        "id_to_breed": {str(int(r["label"])): str(r["breed"]) for _, r in label_rows.iterrows()},
        "id_to_class_name": {str(int(r["label"])): str(r["class_name"]) for _, r in label_rows.iterrows()},
        "id_to_species": {str(int(r["label"])): str(r["species"]) for _, r in label_rows.iterrows()},
        "breed_to_id": {str(r["breed"]): int(r["label"]) for _, r in label_rows.iterrows()},
    }
    save_json(label_map, args.splits_dir / "label_map.json")

    # 汇总数据集清洗与统计报告
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    mode_counts = dict(Counter(all_df["color_mode"].tolist()))
    summary = {
        "dataset": "Oxford-IIIT Pet",
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "num_classes": int(len(label_rows)),
        "num_cat_breeds": int((label_rows["species"] == "cat").sum()),
        "num_dog_breeds": int((label_rows["species"] == "dog").sum()),
        "counts": {
            "total_valid": int(len(all_df)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "corrupted_removed": int(len(corrupted_all)),
            "train_test_overlap_removed": int(len(overlap_ids)),
        },
        "color_modes": mode_counts,
        "resolution_stats": {
            "width_min": int(all_df["width"].min()),
            "width_median": float(all_df["width"].median()),
            "width_max": int(all_df["width"].max()),
            "height_min": int(all_df["height"].min()),
            "height_median": float(all_df["height"].median()),
            "height_max": int(all_df["height"].max()),
        },
        "non_rgb_count": int((all_df["color_mode"] != "RGB").sum()),
        "note": "所有非 RGB 图像（如 RGBA/L/CMYK）在 Dataset.__getitem__ 中统一 convert('RGB') 处理。",
    }
    save_json(summary, args.splits_dir / "dataset_summary.json")

    print("[4/4] 绘制类别分布图...")
    plot_class_distribution(train_df, val_df, test_df, FIGURES_DIR / "01_class_distribution.png")

    print("\n=== 数据整理与划分完成 ===")
    print(f"有效总样本: {summary['counts']['total_valid']} "
          f"(Train={summary['counts']['train']}, Val={summary['counts']['val']}, Test={summary['counts']['test']})")
    print(f"损坏剔除: {summary['counts']['corrupted_removed']} | 非RGB模式图像: {summary['non_rgb_count']} ({mode_counts})")
    print(f"输出目录: {args.splits_dir}")


if __name__ == "__main__":
    main()
