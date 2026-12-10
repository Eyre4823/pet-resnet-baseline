# 角色 1（数据与基线负责人）实验交付与交接报告

## 一、数据集清洗与统一划分（目标 1）

- **数据集**：Oxford-IIIT Pet（共 37 个品种：猫 12 种，狗 25 种）
- **固定随机种子**：`seed = 42`
- **样本统计**：有效总样本 **7349** 张
  - 训练集 `data/splits/train.csv`：**2944** 张（官方 trainval 分层抽样 80%）
  - 验证集 `data/splits/val.csv`：**736** 张（官方 trainval 分层抽样 20%）
  - 测试集 `data/splits/test.csv`：**3669** 张（完整保留官方 test 集，无数据泄露）
- **清洗核查**：损坏剔除 0 张；非 RGB 图像 3 张（已在 `PetSplitDataset` 中统一转为 RGB）。

## 二、ResNet 整图分类基线基准指标（目标 2）

- **模型架构**：`resnet50`（ImageNet 预训练，标准交叉熵损失）
- **最佳权重**：`D:\deeplearning\pet_resnet_baseline\pet_resnet_baseline\outputs\checkpoints\resnet50_baseline_best.pth`（Best Epoch = 13）

| 数据集划分 | Top-1 Acc (%) | Top-5 Acc (%) | Macro-F1 (%) | Weighted-F1 (%) | 猫子集 Top-1 (%) | 狗子集 Top-1 (%) | 错分样本数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Val | 94.43 | 99.46 | 94.48 | 94.46 | 92.02 | 95.58 | 41 |
| **Test** | **91.77** | **99.10** | **91.67** | **91.72** | **87.32** | **93.89** | **302** |

## 三、Top-10 易混淆 / 外观相似品种清单

| 排名 | 品种 A | 品种 B | 物种组合 | 双向误判数 | A→B | B→A | 双向误判率 (%) | 预训练特征相似度 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | american_pit_bull_terrier | staffordshire_bull_terrier | dog-dog | 29 | 24 | 5 | 15.34 | 0.8476 |
| 2 | Birman | Ragdoll | cat-cat | 26 | 6 | 20 | 13.00 | 0.8193 |
| 3 | Bengal | Egyptian_Mau | cat-cat | 15 | 4 | 11 | 7.61 | 0.8329 |
| 4 | american_bulldog | american_pit_bull_terrier | dog-dog | 15 | 2 | 13 | 7.50 | 0.7569 |
| 5 | american_bulldog | staffordshire_bull_terrier | dog-dog | 12 | 3 | 9 | 6.35 | 0.7515 |
| 6 | Birman | Siamese | cat-cat | 11 | 5 | 6 | 5.50 | 0.8643 |
| 7 | Bengal | Maine_Coon | cat-cat | 11 | 5 | 6 | 5.50 | 0.7813 |
| 8 | american_bulldog | boxer | dog-dog | 10 | 4 | 6 | 5.03 | 0.8182 |
| 9 | Maine_Coon | Ragdoll | cat-cat | 9 | 8 | 1 | 4.50 | 0.7548 |
| 10 | British_Shorthair | Russian_Blue | cat-cat | 8 | 5 | 3 | 4.00 | 0.9479 |

## 四、Top-10 困难品种（测试集 F1 最低）

| 品种 | 物种 | 测试样本数 | Precision | Recall | F1-Score | 最常误判为 | 误判数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| american_pit_bull_terrier | dog | 100 | 0.8308 | 0.5400 | 0.6545 | staffordshire_bull_terrier | 24 |
| staffordshire_bull_terrier | dog | 89 | 0.6869 | 0.7640 | 0.7234 | american_bulldog | 9 |
| Ragdoll | cat | 100 | 0.7653 | 0.7500 | 0.7576 | Birman | 20 |
| american_bulldog | dog | 100 | 0.7565 | 0.8700 | 0.8093 | boxer | 4 |
| Birman | cat | 100 | 0.7607 | 0.8900 | 0.8203 | Ragdoll | 6 |
| Bengal | cat | 100 | 0.7672 | 0.8900 | 0.8241 | Maine_Coon | 5 |
| Maine_Coon | cat | 100 | 0.8737 | 0.8300 | 0.8513 | Ragdoll | 8 |
| British_Shorthair | cat | 100 | 0.9529 | 0.8100 | 0.8757 | Russian_Blue | 5 |
| boxer | dog | 99 | 0.8364 | 0.9293 | 0.8804 | american_bulldog | 6 |
| Abyssinian | cat | 98 | 0.8878 | 0.8878 | 0.8878 | Bengal | 5 |

## 五、给 2、3、4 号队友的直接交接清单

- **给 2 号（模型改进/训练方法）**：
  - 统一数据划分：`data/splits/train.csv`、`val.csv`、`test.csv`、`label_map.json`（请直接调用 `src/dataset.py` 的 `build_dataloaders`）。
  - 重点攻关目标：`outputs/similar_breeds/similar_breeds_final.csv` 与上述 Top-10 易混淆品种对。
  - 基准线对比：`outputs/metrics/baseline_overall_metrics.json` 与 `per_class_metrics.csv`。
- **给 3 号（可解释性/局部遮挡验证）**：
  - 对照模型权重：`outputs/checkpoints/resnet50_baseline_best.pth`（用 `src/model.py` 的 `load_baseline_checkpoint` 一键加载）。
  - Grad-CAM 目标层：直接调用 `model.get_gradcam_target_layer()`。
  - 错分高置信样本池：`outputs/metrics/error_samples_test.csv`（已按误判置信度降序排列）。
- **给 4 号（错误样本分析/消融/论文撰写）**：
  - 视觉特征与类中心：`outputs/features/resnet50_baseline_features.npz` 与 `resnet50_class_prototypes.npz`。
  - 高清论文配图（300 DPI）：`outputs/figures/` 下的类别分布图、预训练相似度热力图、训练曲线、混淆矩阵、逐类 F1 图、易混淆对柱状图与 t-SNE 分布图。
