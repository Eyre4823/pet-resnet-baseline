"""统一的数据集与 DataLoader 接口（供 1/2/3/4 号队友共同调用，保证划分与预处理一致）."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT
from .utils import get_default_num_workers


def get_transforms(
    image_size: int = DEFAULT_IMAGE_SIZE,
    is_train: bool = True,
) -> transforms.Compose:
    """构建标准 ResNet 图像预处理与数据增强流水线."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize(int(image_size * 256 / 224)),
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class PetSplitDataset(Dataset):
    """基于统一 CSV 划分表的 Oxford-IIIT Pet 数据集类.

    CSV 必需列：
        - image_id: 图像唯一标识
        - rel_path: 相对项目根目录的图像路径（跨 Windows/Linux 兼容）
        - breed: 品种名称
        - label: 整数标签 [0, 36]
        - species: 'cat' 或 'dog'
    """

    def __init__(
        self,
        csv_path: Path,
        transform: Optional[transforms.Compose] = None,
        root_dir: Path = PROJECT_ROOT,
        return_meta: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir)
        self.df = pd.read_csv(self.csv_path)
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, rel_path: str) -> Path:
        p = Path(rel_path)
        if p.is_absolute():
            return p
        return self.root_dir / p

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(str(row["rel_path"]))
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)

        label = int(row["label"])
        if self.return_meta:
            meta = {
                "image_id": str(row["image_id"]),
                "rel_path": str(row["rel_path"]),
                "breed": str(row["breed"]),
                "species": str(row["species"]),
            }
            return img, label, meta
        return img, label


def build_dataloaders(
    splits_dir: Path,
    batch_size: int = 32,
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_workers: Optional[int] = None,
    pin_memory: bool = True,
    return_meta_eval: bool = False,
) -> Tuple[Dict[str, DataLoader], Dict[str, PetSplitDataset]]:
    """一次性构建 train / val / test 三个标准 DataLoader."""
    if num_workers is None:
        num_workers = get_default_num_workers()

    datasets = {
        "train": PetSplitDataset(
            csv_path=splits_dir / "train.csv",
            transform=get_transforms(image_size=image_size, is_train=True),
            return_meta=False,
        ),
        "val": PetSplitDataset(
            csv_path=splits_dir / "val.csv",
            transform=get_transforms(image_size=image_size, is_train=False),
            return_meta=return_meta_eval,
        ),
        "test": PetSplitDataset(
            csv_path=splits_dir / "test.csv",
            transform=get_transforms(image_size=image_size, is_train=False),
            return_meta=return_meta_eval,
        ),
    }

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
    }
    return loaders, datasets
