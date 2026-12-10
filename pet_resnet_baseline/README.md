# 基于 ResNet 的细粒度宠物品种识别研究（角色 1：数据与基线负责人）

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Oxford--IIIT%20Pet-green.svg)](https://www.robots.ox.ac.uk/~vgg/data/pets/)

本项目面向课程大作业《基于 ResNet 的细粒度宠物品种识别研究》（Oxford-IIIT Pet 数据集，37 个猫狗品种），完整实现 **研究目标（1）宠物品种图像整理与外观相似类别的识别** 与 **研究目标（2）ResNet 整图分类基线与视觉特征提取**，并为 2、3、4 号队友提供统一数据划分、对照模型权重、特征库与评估接口。

---

## 一、分工对应与核心交付物

| 分工任务 | 对应脚本 / 模块 | 核心产出文件 |
| :--- | :--- | :--- |
| **数据清洗与统一分层划分** | `scripts/01_prepare_data.py` | `data/splits/train.csv`、`val.csv`、`test.csv`、`label_map.json`、`dataset_summary.json` |
| **外观相似 / 易混淆类别识别** | `scripts/02_find_similar_breeds.py`<br>`scripts/04_evaluate_baseline.py` | `outputs/similar_breeds/pretrain_similar_breeds_top.csv`<br>`outputs/similar_breeds/similar_breeds_final.csv` |
| **标准 ResNet 整图分类基线** | `scripts/03_train_baseline.py` | `outputs/checkpoints/resnet50_baseline_best.pth`、`outputs/metrics/resnet50_train_history.json` |
| **基准指标与错分样本池** | `scripts/04_evaluate_baseline.py` | `outputs/metrics/baseline_overall_metrics.json`、`per_class_metrics.csv`、`confusion_matrix_test.csv`、`error_samples_test.csv` |
| **视觉特征提取与 t-SNE 可视化** | `scripts/05_extract_features.py` | `outputs/features/resnet50_baseline_features.npz`、`resnet50_class_prototypes.npz` |
| **论文配图与队友交接报告** | `scripts/06_generate_handoff_report.py` | `outputs/figures/01~05_*.png`（300 DPI）、`outputs/HANDOFF_REPORT.md` |

---

## 二、目录结构

```text
pet_resnet_baseline/
├── README.md                          # 项目说明与队友交接接口文档
├── .gitignore                         # 忽略原始大数据集、模型大权重与缓存
├── requirements.txt                   # 常规依赖清单（复用本地 PyTorch）
├── run_all.py                         # 一键串联执行 01~06 全部流程
├── run_windows.bat                    # Windows 一键运行脚本
├── push_to_github.bat                 # Windows 一键推送到 GitHub 仓库脚本
├── src/
│   ├── config.py                      # 统一路径、固定随机种子（42）、37 品种与先验相似组配置
│   ├── dataset.py                     # 统一 PyTorch Dataset / DataLoader（1/2/3/4 号共用）
│   ├── model.py                       # ResNet 基线模型（含特征提取与 Grad-CAM 目标层接口）
│   └── utils.py                       # 随机种子、设备检测、中文字体与指标计算工具
├── scripts/
│   ├── 01_prepare_data.py             # 下载/校验 Oxford-IIIT Pet，80/20 分层划分 train/val，保留官方 test
│   ├── 02_find_similar_breeds.py      # ImageNet 预训练 ResNet-50 原型余弦相似度分析
│   ├── 03_train_baseline.py           # 差分学习率 AdamW + Cosine 退火 + AMP 混合精度训练
│   ├── 04_evaluate_baseline.py        # 总体/逐类基准指标、混淆矩阵、Top 易混淆品种对与错分明细
│   ├── 05_extract_features.py         # 提取 2048 维全局视觉特征、类原型与困难品种 t-SNE 图
│   └── 06_generate_handoff_report.py  # 自动读取真实实验指标生成队友交接报告
└── tests/
    └── smoke_test.py                  # 离线合成数据冒烟测试（数秒内验证环境与代码）
```

---

## 三、快速开始（Windows / `D:\deeplearning`）

### 1. 克隆仓库并进入目录
```bash
git clone https://github.com/Eyre4823/pet-resnet-baseline.git
cd pet-resnet-baseline
```

### 2. 激活 PyTorch 环境并补装辅助库
请先激活你本地已配置好的 PyTorch 环境（例如 `conda activate your_env`），然后安装辅助依赖（不会覆盖已安装的 PyTorch）：
```bash
pip install -r requirements.txt
```

### 3. 一键运行全部 6 个步骤
```bash
python run_all.py --arch resnet50 --epochs 20 --batch-size 32
```
- 也可在激活环境后直接运行 `run_windows.bat`。
- 若显存较小（如 6GB），可将 `--batch-size` 调整为 `16`；若需先快速试跑流程，可运行 `python run_all.py --arch resnet18 --epochs 3`。
- 离线自检：`python tests/smoke_test.py`。
- 若数据集下载缓慢，可手动下载 `images.tar.gz` 与 `annotations.tar.gz` 解压至 `data/raw/oxford-iiit-pet/` 后加 `--no-download` 运行。

---

## 四、给 2、3、4 号队友的统一调用接口

### 1. 统一数据加载（2 / 3 / 4 号共用，保证划分与预处理完全一致）
```python
from pathlib import Path
from src.dataset import build_dataloaders

loaders, datasets = build_dataloaders(
    splits_dir=Path("data/splits"),
    batch_size=32,
    image_size=224,
)
train_loader, val_loader, test_loader = loaders["train"], loaders["val"], loaders["test"]
```

### 2. 加载对照模型、提取特征与获取 Grad-CAM 目标层（3 / 4 号共用）
```python
from pathlib import Path
from src.model import load_baseline_checkpoint

model, ckpt = load_baseline_checkpoint(
    Path("outputs/checkpoints/resnet50_baseline_best.pth"),
    device="cuda",
)

# 1) 获取 Grad-CAM 推荐卷积层（layer4[-1]）
target_layer = model.get_gradcam_target_layer()

# 2) 前向推理并同步获取 2048 维全局特征
logits, features = model(images, return_features=True)
```

### 3. 协作分工衔接
- **给 2 号（模型与训练方法改进）**：直接使用 `data/splits/*.csv` 统一划分，重点围绕 `outputs/similar_breeds/similar_breeds_final.csv` 中的高混淆品种对设计细粒度方法，并与 `outputs/metrics/baseline_overall_metrics.json` 对比提升幅度。
- **给 3 号（判别区域可视化与局部遮挡验证）**：加载 `resnet50_baseline_best.pth` 作为对照模型，结合 `outputs/metrics/error_samples_test.csv`（按高置信误判降序排列）开展 Grad-CAM 与局部遮挡敏感性对比实验。
- **给 4 号（错误样本分析、消融评估与论文撰写）**：直接引用 `outputs/features/resnet50_baseline_features.npz`、`outputs/figures/` 下的高清配图及 `outputs/HANDOFF_REPORT.md` 汇总表。


## 已完成的基线实验（2026-12-10）

使用现有 `D:\deeplearning\env` 环境、RTX 4050 Laptop GPU 6GB 完成真实训练与测试。

| 项目 | 结果 |
| --- | --- |
| 模型 | ImageNet 预训练 ResNet-50 |
| 配置 | 最多 20 轮，batch=16，seed=42，AdamW，AMP |
| 实际训练 | 19 轮，原脚本验证集早停规则，最佳第 13 轮 |
| 训练耗时 | 19.0 分钟（不含下载、准备和评估） |
| 数据划分 | Train=2943，Val=736，官方 Test=3669；损坏图片剔除 1 张 |
| 最佳验证 Top-1 | 94.43% |
| 测试 Top-1 / Top-5 | 91.77% / 99.10% |
| 测试 Macro-F1 | 91.67% |
| 测试错分 | 302 / 3669 |

[完整交接报告](outputs/HANDOFF_REPORT.md) · [总体指标](outputs/metrics/baseline_overall_metrics.json) · [训练历史](outputs/metrics/resnet50_train_history.json)

![训练曲线](outputs/figures/03_resnet50_training_curves.png)

最佳权重位于本机 `outputs/checkpoints/resnet50_baseline_best.pth`，2048 维特征位于 `outputs/features/`。
原始图片、模型权重与二进制特征未上传；仓库包含统一划分、实际指标、混淆矩阵、错分明细及图表。

这次结果属于单种子整图分类基线。测试集混淆对用于最终错误分析；后续改进方法应使用训练/验证集选择方案，保留测试集用于最终评估。
细粒度改进、Grad-CAM/遮挡验证与消融实验仍由后续分工完成，不能将本基线交接报告视为整份课程论文。
