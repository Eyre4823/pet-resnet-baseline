"""标准 ResNet 整图分类基线模型与视觉特征提取接口（供 1/2/3/4 号队友共用）."""

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models


def _build_resnet_backbone(arch: str, pretrained: bool) -> nn.Module:
    """兼容 torchvision 新旧版本的 ResNet 预训练权重加载."""
    arch = arch.lower()
    weight_map = {
        "resnet18": (models.resnet18, getattr(models, "ResNet18_Weights", None)),
        "resnet34": (models.resnet34, getattr(models, "ResNet34_Weights", None)),
        "resnet50": (models.resnet50, getattr(models, "ResNet50_Weights", None)),
        "resnet101": (models.resnet101, getattr(models, "ResNet101_Weights", None)),
    }
    if arch not in weight_map:
        raise ValueError(f"不支持的 ResNet 架构: {arch}，可选: {list(weight_map.keys())}")

    builder, weights_enum = weight_map[arch]
    if weights_enum is not None:
        weights = weights_enum.DEFAULT if pretrained else None
        return builder(weights=weights)
    return builder(pretrained=pretrained)


class ResNetPetBaseline(nn.Module):
    """标准 ResNet 整图分类基线模型.

    设计要点：
      - 保留完整 ResNet 骨干网络（默认 ResNet-50），替换最后的全连接分类头。
      - 提供 extract_features() 提取全局平均池化后的视觉特征（ResNet-50 为 2048 维）。
      - 提供 get_gradcam_target_layer() 方便 3 号队友直接做 Grad-CAM / 遮挡可解释性对比。
    """

    def __init__(
        self,
        arch: str = "resnet50",
        num_classes: int = 37,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.arch = arch.lower()
        self.num_classes = num_classes

        self.backbone = _build_resnet_backbone(self.arch, pretrained=pretrained)
        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取全局池化后的视觉特征向量，形状为 (B, feature_dim)."""
        return self.backbone(x)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """前向传播，可选同时返回 logits 与全局特征向量."""
        feats = self.extract_features(x)
        logits = self.classifier(self.dropout(feats))
        if return_features:
            return logits, feats
        return logits

    def get_gradcam_target_layer(self) -> nn.Module:
        """返回推荐的 Grad-CAM 目标卷积层（layer4 最后一个残差块），供 3/4 号直接调用."""
        return self.backbone.layer4[-1]

    def get_param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float = 1e-4):
        """差分学习率参数组：骨干网络使用较小学习率，新分类头使用较大学习率."""
        return [
            {"params": self.backbone.parameters(), "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": self.classifier.parameters(), "lr": head_lr, "weight_decay": weight_decay},
        ]


def load_baseline_checkpoint(
    checkpoint_path: Path,
    device: torch.device | str = "cpu",
) -> Tuple[ResNetPetBaseline, Dict]:
    """一键加载角色 1 训练好的 Baseline 权重（供 2/3/4 号队友直接作为对照模型）."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ResNetPetBaseline(
        arch=ckpt.get("arch", "resnet50"),
        num_classes=ckpt.get("num_classes", 37),
        pretrained=False,
        dropout=ckpt.get("dropout", 0.2),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
