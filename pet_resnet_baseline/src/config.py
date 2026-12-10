"""全局配置与路径管理（支持 Windows D:\\deeplearning 与 Linux/macOS 跨平台运行）."""

from pathlib import Path
from typing import Dict, List

# 项目根目录：自动定位到 pet_resnet_baseline/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 默认目录结构
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
METRICS_DIR = OUTPUT_DIR / "metrics"
FEATURES_DIR = OUTPUT_DIR / "features"
SIMILAR_DIR = OUTPUT_DIR / "similar_breeds"
FIGURES_DIR = OUTPUT_DIR / "figures"

# 固定随机种子，确保全组实验划分与基准可复现
DEFAULT_SEED = 42

# ImageNet 标准化参数（ResNet 预训练权重标准输入）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE = 224

# Oxford-IIIT Pet 中 12 个猫品种（数据集官方规范：猫品种文件名前缀首字母大写）
CAT_BREEDS = {
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Egyptian_Mau",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Russian_Blue",
    "Siamese",
    "Sphynx",
}

# 领域先验视觉相似品种组（用于与数据驱动相似度、基线混淆矩阵交叉验证）
PRIOR_SIMILAR_GROUPS: Dict[str, List[str]] = {
    "梗犬类（体型/脸型/短毛相近）": [
        "american_pit_bull_terrier",
        "staffordshire_bull_terrier",
        "american_bulldog",
        "boxer",
    ],
    "重点色长毛猫（毛色与面部色块相近）": [
        "Birman",
        "Ragdoll",
        "Siamese",
    ],
    "蓝灰短毛猫（毛色高度相近）": [
        "British_Shorthair",
        "Russian_Blue",
    ],
    "斑纹短毛猫（条纹/斑点纹理相近）": [
        "Abyssinian",
        "Bengal",
        "Egyptian_Mau",
    ],
    "大型白色长毛犬（毛色与轮廓相近）": [
        "great_pyrenees",
        "samoyed",
    ],
    "垂耳猎犬/獚犬类（耳形与毛质相近）": [
        "basset_hound",
        "beagle",
        "english_cocker_spaniel",
        "english_setter",
    ],
    "小型犬（体型/耳形/头部轮廓相近）": [
        "chihuahua",
        "miniature_pinscher",
        "japanese_chin",
        "pomeranian",
        "yorkshire_terrier",
    ],
    "长毛牧羊/玩具犬（长毛纹理相近）": [
        "havanese",
        "wheaten_terrier",
        "scottish_terrier",
    ],
}


def ensure_dirs() -> None:
    """确保所有输出目录存在."""
    for d in [
        DATA_RAW_DIR,
        SPLITS_DIR,
        OUTPUT_DIR,
        CHECKPOINT_DIR,
        METRICS_DIR,
        FEATURES_DIR,
        SIMILAR_DIR,
        FIGURES_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
