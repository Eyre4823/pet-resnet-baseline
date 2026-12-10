"""一键运行角色 1（数据与基线负责人）全部流程（步骤 01 ~ 06）.

用法示例（在 D:\\deeplearning\\pet_resnet_baseline 目录下执行）：
  python run_all.py
  python run_all.py --arch resnet50 --epochs 20 --batch-size 32
  python run_all.py --arch resnet18 --epochs 5 --batch-size 32   # 快速试跑
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str]) -> None:
    print("\n" + "=" * 72)
    print(f">>> {title}")
    print(">>> 命令:", " ".join(cmd))
    print("=" * 72)
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"\n[错误] 步骤失败（exit code={result.returncode}）: {title}")
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="一键运行角色 1 全部数据清洗、相似类识别与 ResNet Baseline 流程")
    parser.add_argument("--arch", type=str, default="resnet50", choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true", help="若已手动下载数据集到 data/raw，可加此参数")
    args = parser.parse_args()

    py = sys.executable
    ckpt_path = PROJECT_ROOT / "outputs" / "checkpoints" / f"{args.arch}_baseline_best.pth"

    step1 = [py, "scripts/01_prepare_data.py", "--seed", str(args.seed)]
    if args.no_download:
        step1.append("--no-download")

    steps = [
        ("步骤 1/6：下载、清洗并分层划分 Oxford-IIIT Pet 数据集", step1),
        (
            "步骤 2/6：提取预训练特征并识别外观相似品种（先验相似类清单）",
            [py, "scripts/02_find_similar_breeds.py", "--arch", args.arch, "--batch-size", str(args.batch_size), "--seed", str(args.seed)],
        ),
        (
            "步骤 3/6：训练标准 ResNet 整图分类基线模型",
            [
                py,
                "scripts/03_train_baseline.py",
                "--arch",
                args.arch,
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--backbone-lr",
                str(args.backbone_lr),
                "--head-lr",
                str(args.head_lr),
                "--seed",
                str(args.seed),
            ],
        ),
        (
            "步骤 4/6：评估基准指标、混淆矩阵与最终易混淆品种清单",
            [py, "scripts/04_evaluate_baseline.py", "--checkpoint", str(ckpt_path), "--batch-size", str(args.batch_size)],
        ),
        (
            "步骤 5/6：提取 2048 维视觉特征并绘制困难品种 t-SNE 图",
            [py, "scripts/05_extract_features.py", "--checkpoint", str(ckpt_path), "--batch-size", str(args.batch_size), "--seed", str(args.seed)],
        ),
        (
            "步骤 6/6：汇总真实指标生成给 2/3/4 号队友的交接报告",
            [py, "scripts/06_generate_handoff_report.py"],
        ),
    ]

    for title, cmd in steps:
        run_step(title, cmd)

    print("\n" + "=" * 72)
    print("全部 6 个步骤已顺利完成！")
    print(f"交接报告请查看: {PROJECT_ROOT / 'outputs' / 'HANDOFF_REPORT.md'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
