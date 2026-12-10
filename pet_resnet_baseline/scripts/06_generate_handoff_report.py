"""步骤 6：自动汇总真实实验产物，生成给 2、3、4 号队友的交接报告（outputs/HANDOFF_REPORT.md）."""

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import METRICS_DIR, OUTPUT_DIR, SIMILAR_DIR, SPLITS_DIR  # noqa: E402
from src.utils import load_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="生成角色 1（数据与基线负责人）真实指标交接报告")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--output-file", type=Path, default=OUTPUT_DIR / "HANDOFF_REPORT.md")
    args = parser.parse_args()

    summary = load_json(args.splits_dir / "dataset_summary.json")
    metrics = load_json(METRICS_DIR / "baseline_overall_metrics.json")
    per_class_df = pd.read_csv(METRICS_DIR / "per_class_metrics.csv")
    similar_df = pd.read_csv(SIMILAR_DIR / "similar_breeds_final.csv")

    hardest_10 = per_class_df.sort_values("f1_score", ascending=True).head(10)
    top_pairs_10 = similar_df.head(10)

    lines = [
        "# 角色 1（数据与基线负责人）实验交付与交接报告",
        "",
        "## 一、数据集清洗与统一划分（目标 1）",
        "",
        f"- **数据集**：{summary['dataset']}（共 {summary['num_classes']} 个品种：猫 {summary['num_cat_breeds']} 种，狗 {summary['num_dog_breeds']} 种）",
        f"- **固定随机种子**：`seed = {summary['seed']}`",
        f"- **样本统计**：有效总样本 **{summary['counts']['total_valid']}** 张",
        f"  - 训练集 `data/splits/train.csv`：**{summary['counts']['train']}** 张（官方 trainval 分层抽样 80%）",
        f"  - 验证集 `data/splits/val.csv`：**{summary['counts']['val']}** 张（官方 trainval 分层抽样 20%）",
        f"  - 测试集 `data/splits/test.csv`：**{summary['counts']['test']}** 张（完整保留官方 test 集，无数据泄露）",
        f"- **清洗核查**：损坏剔除 {summary['counts']['corrupted_removed']} 张；非 RGB 图像 {summary['non_rgb_count']} 张（已在 `PetSplitDataset` 中统一转为 RGB）。",
        "",
        "## 二、ResNet 整图分类基线基准指标（目标 2）",
        "",
        f"- **模型架构**：`{metrics['arch']}`（ImageNet 预训练，标准交叉熵损失）",
        f"- **最佳权重**：`{metrics['checkpoint']}`（Best Epoch = {metrics['best_epoch']}）",
        "",
        "| 数据集划分 | Top-1 Acc (%) | Top-5 Acc (%) | Macro-F1 (%) | Weighted-F1 (%) | 猫子集 Top-1 (%) | 狗子集 Top-1 (%) | 错分样本数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Val | {metrics['val']['top1_acc']:.2f} | {metrics['val']['top5_acc']:.2f} | {metrics['val']['macro_f1']:.2f} | {metrics['val']['weighted_f1']:.2f} | {metrics['val']['cat_top1_acc']:.2f} | {metrics['val']['dog_top1_acc']:.2f} | {metrics['val']['num_errors']} |",
        f"| **Test** | **{metrics['test']['top1_acc']:.2f}** | **{metrics['test']['top5_acc']:.2f}** | **{metrics['test']['macro_f1']:.2f}** | **{metrics['test']['weighted_f1']:.2f}** | **{metrics['test']['cat_top1_acc']:.2f}** | **{metrics['test']['dog_top1_acc']:.2f}** | **{metrics['test']['num_errors']}** |",
        "",
        "## 三、Top-10 易混淆 / 外观相似品种清单",
        "",
        "| 排名 | 品种 A | 品种 B | 物种组合 | 双向误判数 | A→B | B→A | 双向误判率 (%) | 预训练特征相似度 |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, r in top_pairs_10.iterrows():
        sim_str = f"{r['pretrain_cosine_sim']:.4f}" if pd.notna(r["pretrain_cosine_sim"]) else "-"
        lines.append(
            f"| {int(r['rank'])} | {r['breed_a']} | {r['breed_b']} | {r['species_pair']} | "
            f"{int(r['mutual_errors'])} | {int(r['a_pred_as_b'])} | {int(r['b_pred_as_a'])} | "
            f"{r['mutual_error_rate']:.2f} | {sim_str} |"
        )

    lines.extend(
        [
            "",
            "## 四、Top-10 困难品种（测试集 F1 最低）",
            "",
            "| 品种 | 物种 | 测试样本数 | Precision | Recall | F1-Score | 最常误判为 | 误判数 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
        ]
    )

    for _, r in hardest_10.iterrows():
        lines.append(
            f"| {r['breed']} | {r['species']} | {int(r['support'])} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1_score']:.4f} | {r['most_confused_with']} | {int(r['most_confused_count'])} |"
        )

    lines.extend(
        [
            "",
            "## 五、给 2、3、4 号队友的直接交接清单",
            "",
            "- **给 2 号（模型改进/训练方法）**：",
            "  - 统一数据划分：`data/splits/train.csv`、`val.csv`、`test.csv`、`label_map.json`（请直接调用 `src/dataset.py` 的 `build_dataloaders`）。",
            "  - 重点攻关目标：`outputs/similar_breeds/similar_breeds_final.csv` 与上述 Top-10 易混淆品种对。",
            "  - 基准线对比：`outputs/metrics/baseline_overall_metrics.json` 与 `per_class_metrics.csv`。",
            "- **给 3 号（可解释性/局部遮挡验证）**：",
            "  - 对照模型权重：`outputs/checkpoints/resnet50_baseline_best.pth`（用 `src/model.py` 的 `load_baseline_checkpoint` 一键加载）。",
            "  - Grad-CAM 目标层：直接调用 `model.get_gradcam_target_layer()`。",
            "  - 错分高置信样本池：`outputs/metrics/error_samples_test.csv`（已按误判置信度降序排列）。",
            "- **给 4 号（错误样本分析/消融/论文撰写）**：",
            "  - 视觉特征与类中心：`outputs/features/resnet50_baseline_features.npz` 与 `resnet50_class_prototypes.npz`。",
            "  - 高清论文配图（300 DPI）：`outputs/figures/` 下的类别分布图、预训练相似度热力图、训练曲线、混淆矩阵、逐类 F1 图、易混淆对柱状图与 t-SNE 分布图。",
            "",
        ]
    )

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"[交接报告已生成] {args.output_file}")


if __name__ == "__main__":
    main()
