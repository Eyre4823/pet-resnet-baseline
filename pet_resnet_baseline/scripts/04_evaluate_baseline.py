"""步骤 4：ResNet Baseline 基准指标评估、混淆统计与最终相似类/易混淆清单生成（对应研究目标 1、2）.

输出内容（直接交接给 2、3、4 号队友）：
  1. outputs/metrics/baseline_overall_metrics.json    : Val/Test 总体 Top-1/Top-5/Macro-F1/猫狗分集指标
  2. outputs/metrics/per_class_metrics.csv            : 37 品种逐类 Precision/Recall/F1/最常误判类别
  3. outputs/metrics/confusion_matrix_test.csv        : 37x37 测试集混淆矩阵
  4. outputs/metrics/error_samples_test.csv           : 测试集全部错分样本明细（供 3/4 号做错误与背景分析）
  5. outputs/similar_breeds/similar_breeds_final.csv  : 融合「预训练余弦相似度 + 基线实际混淆次数」的最终相似/易混淆清单
  6. outputs/figures/04_*.png                         : 混淆矩阵热力图、逐类 F1 柱状图、Top 易混淆品种对柱状图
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
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CHECKPOINT_DIR,
    DEFAULT_IMAGE_SIZE,
    FIGURES_DIR,
    METRICS_DIR,
    PRIOR_SIMILAR_GROUPS,
    SIMILAR_DIR,
    SPLITS_DIR,
    ensure_dirs,
)
from src.dataset import PetSplitDataset, get_transforms  # noqa: E402
from src.model import load_baseline_checkpoint  # noqa: E402
from src.utils import (  # noqa: E402
    compute_topk_accuracy,
    get_default_num_workers,
    get_device,
    load_json,
    save_json,
    setup_matplotlib_fonts,
)


def find_prior_group_tag(breed_a: str, breed_b: str) -> str:
    for group_name, members in PRIOR_SIMILAR_GROUPS.items():
        if breed_a in members and breed_b in members:
            return group_name
    return ""


@torch.no_grad()
def run_inference(model, loader, device):
    all_logits = []
    all_labels = []
    all_meta = []

    for images, labels, meta in tqdm(loader, desc="推理评估", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.cpu())
        all_labels.append(labels)

        bs = len(labels)
        for i in range(bs):
            all_meta.append(
                {
                    "image_id": meta["image_id"][i],
                    "rel_path": meta["rel_path"][i],
                    "breed": meta["breed"][i],
                    "species": meta["species"][i],
                }
            )

    logits_t = torch.cat(all_logits, dim=0)
    labels_t = torch.cat(all_labels, dim=0)
    probs_t = F.softmax(logits_t, dim=1)
    preds_t = logits_t.argmax(dim=1)
    return logits_t, probs_t, preds_t, labels_t, all_meta


def compute_split_summary(logits_t, preds_t, labels_t, meta_list) -> Dict:
    y_true = labels_t.numpy()
    y_pred = preds_t.numpy()
    topk = compute_topk_accuracy(logits_t, labels_t, topk=(1, 5))

    species = np.array([m["species"] for m in meta_list])
    cat_mask = species == "cat"
    dog_mask = species == "dog"

    cat_acc = float((y_pred[cat_mask] == y_true[cat_mask]).mean() * 100.0) if cat_mask.any() else 0.0
    dog_acc = float((y_pred[dog_mask] == y_true[dog_mask]).mean() * 100.0) if dog_mask.any() else 0.0

    return {
        "num_samples": int(len(y_true)),
        "top1_acc": round(topk[1], 2),
        "top5_acc": round(topk[5], 2),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0), 2),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0), 2),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100.0), 2),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100.0), 2),
        "cat_top1_acc": round(cat_acc, 2),
        "dog_top1_acc": round(dog_acc, 2),
        "num_errors": int((y_pred != y_true).sum()),
    }


def plot_confusion_matrix(cm: np.ndarray, breed_names: List[str], save_path: Path) -> None:
    setup_matplotlib_fonts()
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12), dpi=200)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(breed_names)))
    ax.set_yticks(np.arange(len(breed_names)))
    ax.set_xticklabels(breed_names, rotation=65, ha="right", fontsize=7.5)
    ax.set_yticklabels(breed_names, fontsize=7.5)
    ax.set_xlabel("Predicted Breed")
    ax.set_ylabel("True Breed")
    ax.set_title("ResNet Baseline 测试集归一化混淆矩阵（37×37）", fontsize=13, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_per_class_f1(per_class_df: pd.DataFrame, save_path: Path) -> None:
    setup_matplotlib_fonts()
    df_sorted = per_class_df.sort_values("f1_score", ascending=True)
    colors = ["#E53E3E" if v < 0.85 else "#3182CE" for v in df_sorted["f1_score"]]

    fig, ax = plt.subplots(figsize=(10, 11), dpi=200)
    ax.barh(df_sorted["breed"], df_sorted["f1_score"] * 100.0, color=colors)
    ax.axvline(df_sorted["f1_score"].mean() * 100.0, color="#2D3748", linestyle="--", label="Macro-F1 均值")
    ax.set_xlabel("F1-Score (%)")
    ax.set_title("ResNet Baseline 37 个宠物品种逐类 F1 排名（红色为重点困难类别）")
    ax.set_xlim(0, 105)
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_confused_pairs(pairs_df: pd.DataFrame, save_path: Path, top_n: int = 15) -> None:
    setup_matplotlib_fonts()
    top_df = pairs_df[pairs_df["mutual_errors"] > 0].head(top_n)
    if top_df.empty:
        return
    labels = [f"{r['breed_a']} <-> {r['breed_b']}" for _, r in top_df.iterrows()][::-1]
    counts = top_df["mutual_errors"].tolist()[::-1]

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=200)
    bars = ax.barh(labels, counts, color="#DD6B20")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2, str(int(cnt)), va="center", fontsize=9)
    ax.set_xlabel("测试集双向误判样本数 (张)")
    ax.set_title(f"ResNet Baseline 测试集 Top-{len(top_df)} 最易混淆品种对")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 ResNet Baseline 并生成最终相似/易混淆品种清单")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "resnet50_baseline_best.pth")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=get_default_num_workers())
    args = parser.parse_args()

    ensure_dirs()
    device = get_device()
    print(f"[Baseline评估] 加载权重: {args.checkpoint} | 设备: {device}")

    model, ckpt = load_baseline_checkpoint(args.checkpoint, device=device)
    image_size = int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE))
    label_map = load_json(args.splits_dir / "label_map.json")
    num_classes = int(label_map["num_classes"])
    id_to_breed: Dict[int, str] = {int(k): v for k, v in label_map["id_to_breed"].items()}
    id_to_species: Dict[int, str] = {int(k): v for k, v in label_map["id_to_species"].items()}
    breed_names = [id_to_breed[i] for i in range(num_classes)]

    eval_tf = get_transforms(image_size=image_size, is_train=False)
    val_ds = PetSplitDataset(args.splits_dir / "val.csv", transform=eval_tf, return_meta=True)
    test_ds = PetSplitDataset(args.splits_dir / "test.csv", transform=eval_tf, return_meta=True)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    val_logits, _, val_preds, val_labels, val_meta = run_inference(model, val_loader, device)
    test_logits, test_probs, test_preds, test_labels, test_meta = run_inference(model, test_loader, device)

    val_summary = compute_split_summary(val_logits, val_preds, val_labels, val_meta)
    test_summary = compute_split_summary(test_logits, test_preds, test_labels, test_meta)

    overall_report = {
        "arch": ckpt.get("arch", "resnet50"),
        "checkpoint": str(args.checkpoint),
        "best_epoch": ckpt.get("best_epoch"),
        "val": val_summary,
        "test": test_summary,
    }
    save_json(overall_report, METRICS_DIR / "baseline_overall_metrics.json")

    # 测试集逐类指标与混淆矩阵
    y_true = test_labels.numpy()
    y_pred = test_preds.numpy()
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_df = pd.DataFrame(cm, index=breed_names, columns=breed_names)
    cm_df.to_csv(METRICS_DIR / "confusion_matrix_test.csv", encoding="utf-8-sig")

    cls_rep = classification_report(
        y_true, y_pred, labels=list(range(num_classes)), target_names=breed_names, output_dict=True, zero_division=0
    )
    per_class_rows = []
    for i, breed in enumerate(breed_names):
        row_cm = cm[i].copy()
        row_cm[i] = -1
        top_conf_idx = int(np.argmax(row_cm))
        top_conf_cnt = int(row_cm[top_conf_idx])
        per_class_rows.append(
            {
                "label": i,
                "breed": breed,
                "species": id_to_species[i],
                "support": int(cls_rep[breed]["support"]),
                "precision": round(float(cls_rep[breed]["precision"]), 4),
                "recall": round(float(cls_rep[breed]["recall"]), 4),
                "f1_score": round(float(cls_rep[breed]["f1-score"]), 4),
                "num_errors": int(cm[i].sum() - cm[i, i]),
                "most_confused_with": id_to_breed[top_conf_idx] if top_conf_cnt > 0 else "None",
                "most_confused_count": top_conf_cnt if top_conf_cnt > 0 else 0,
            }
        )
    per_class_df = pd.DataFrame(per_class_rows).sort_values("f1_score", ascending=True).reset_index(drop=True)
    per_class_df.to_csv(METRICS_DIR / "per_class_metrics.csv", index=False, encoding="utf-8-sig")

    # 导出测试集错分样本清单（供 3/4 号做可视化、遮挡与背景线索排查）
    error_rows = []
    probs_np = test_probs.numpy()
    for idx in range(len(y_true)):
        t_id = int(y_true[idx])
        p_id = int(y_pred[idx])
        if t_id != p_id:
            error_rows.append(
                {
                    "image_id": test_meta[idx]["image_id"],
                    "rel_path": test_meta[idx]["rel_path"],
                    "species": test_meta[idx]["species"],
                    "true_label": t_id,
                    "true_breed": id_to_breed[t_id],
                    "pred_label": p_id,
                    "pred_breed": id_to_breed[p_id],
                    "true_prob": round(float(probs_np[idx, t_id]), 4),
                    "pred_prob": round(float(probs_np[idx, p_id]), 4),
                    "prob_margin": round(float(probs_np[idx, p_id] - probs_np[idx, t_id]), 4),
                }
            )
    error_df = pd.DataFrame(error_rows)
    if not error_df.empty:
        error_df = error_df.sort_values("pred_prob", ascending=False).reset_index(drop=True)
    error_df.to_csv(METRICS_DIR / "error_samples_test.csv", index=False, encoding="utf-8-sig")

    # 融合预训练视觉相似度 + 测试集双向混淆统计 -> 最终相似/易混淆品种清单
    pretrain_sim_path = SIMILAR_DIR / "pretrain_cosine_similarity_matrix.csv"
    pretrain_sim = pd.read_csv(pretrain_sim_path, index_col=0) if pretrain_sim_path.exists() else None

    pair_rows = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            ba, bb = id_to_breed[i], id_to_breed[j]
            err_ab = int(cm[i, j])
            err_ba = int(cm[j, i])
            mutual = err_ab + err_ba
            total_ab = int(cm[i].sum() + cm[j].sum())
            mutual_rate = mutual / max(total_ab, 1)
            cos_sim = float(pretrain_sim.loc[ba, bb]) if pretrain_sim is not None else float("nan")
            pair_rows.append(
                {
                    "breed_a": ba,
                    "breed_b": bb,
                    "species_pair": f"{id_to_species[i]}-{id_to_species[j]}",
                    "mutual_errors": mutual,
                    "a_pred_as_b": err_ab,
                    "b_pred_as_a": err_ba,
                    "mutual_error_rate": round(mutual_rate * 100.0, 2),
                    "pretrain_cosine_sim": round(cos_sim, 4) if not np.isnan(cos_sim) else None,
                    "prior_group": find_prior_group_tag(ba, bb),
                }
            )

    pairs_df = (
        pd.DataFrame(pair_rows)
        .sort_values(by=["mutual_errors", "pretrain_cosine_sim"], ascending=[False, False])
        .reset_index(drop=True)
    )
    pairs_df.insert(0, "rank", np.arange(1, len(pairs_df) + 1))
    pairs_df.to_csv(METRICS_DIR / "confused_pairs_test.csv", index=False, encoding="utf-8-sig")

    # 最终交付给全组的重点相似/易混淆清单（Top-20，兼顾实际混淆与高视觉相似度）
    final_similar_df = pairs_df.head(20)
    final_similar_df.to_csv(SIMILAR_DIR / "similar_breeds_final.csv", index=False, encoding="utf-8-sig")

    # 绘图
    plot_confusion_matrix(cm, breed_names, FIGURES_DIR / "04_confusion_matrix_test.png")
    plot_per_class_f1(per_class_df, FIGURES_DIR / "04_per_class_f1_ranking.png")
    plot_confused_pairs(pairs_df, FIGURES_DIR / "04_top_confused_pairs.png", top_n=15)

    print("\n=== Baseline 基准指标汇总 ===")
    print(f"Val  -> Top-1: {val_summary['top1_acc']:.2f}% | Top-5: {val_summary['top5_acc']:.2f}% | Macro-F1: {val_summary['macro_f1']:.2f}%")
    print(f"Test -> Top-1: {test_summary['top1_acc']:.2f}% | Top-5: {test_summary['top5_acc']:.2f}% | Macro-F1: {test_summary['macro_f1']:.2f}% "
          f"(猫: {test_summary['cat_top1_acc']:.2f}%, 狗: {test_summary['dog_top1_acc']:.2f}%)")
    print(f"测试集错分样本数: {test_summary['num_errors']} / {test_summary['num_samples']}")
    print("\nTop-8 最易混淆品种对:")
    for _, r in final_similar_df.head(8).iterrows():
        print(f"  #{int(r['rank']):02d} {r['breed_a']} <-> {r['breed_b']} "
              f"(双向误判={int(r['mutual_errors'])}, A->B={int(r['a_pred_as_b'])}, B->A={int(r['b_pred_as_a'])}, "
              f"预训练相似度={r['pretrain_cosine_sim']})")


if __name__ == "__main__":
    main()
