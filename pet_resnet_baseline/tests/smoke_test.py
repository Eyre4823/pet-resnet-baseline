"""离线冒烟测试：使用极小合成数据集验证 steps 02~06 的代码逻辑与依赖完整性."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import save_json  # noqa: E402


def create_synthetic_splits(tmp_dir: Path) -> Path:
    img_dir = tmp_dir / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = tmp_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    breeds = [
        ("Abyssinian", "cat"),
        ("Birman", "cat"),
        ("Ragdoll", "cat"),
        ("boxer", "dog"),
        ("beagle", "dog"),
        ("samoyed", "dog"),
    ]
    rows_by_split = {"train": [], "val": [], "test": []}
    rng = np.random.default_rng(42)

    for label, (breed, species) in enumerate(breeds):
        for split_name, count in [("train", 4), ("val", 2), ("test", 3)]:
            for k in range(count):
                img_id = f"{breed}_{split_name}_{k}"
                p = img_dir / f"{img_id}.jpg"
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(p)
                rows_by_split[split_name].append(
                    {
                        "image_id": img_id,
                        "rel_path": str(p),
                        "breed": breed,
                        "class_name": breed,
                        "label": label,
                        "species": species,
                        "width": 64,
                        "height": 64,
                        "aspect_ratio": 1.0,
                        "color_mode": "RGB",
                        "official_split": "test" if split_name == "test" else "trainval",
                    }
                )

    for split_name, rows in rows_by_split.items():
        pd.DataFrame(rows).to_csv(splits_dir / f"{split_name}.csv", index=False, encoding="utf-8-sig")

    label_map = {
        "num_classes": len(breeds),
        "id_to_breed": {str(i): b for i, (b, _) in enumerate(breeds)},
        "id_to_class_name": {str(i): b for i, (b, _) in enumerate(breeds)},
        "id_to_species": {str(i): s for i, (_, s) in enumerate(breeds)},
        "breed_to_id": {b: i for i, (b, _) in enumerate(breeds)},
    }
    save_json(label_map, splits_dir / "label_map.json")
    save_json(
        {
            "dataset": "Oxford-IIIT Pet (Synthetic Smoke Test)",
            "seed": 42,
            "val_ratio": 0.2,
            "num_classes": len(breeds),
            "num_cat_breeds": 3,
            "num_dog_breeds": 3,
            "counts": {
                "total_valid": 54,
                "train": 24,
                "val": 12,
                "test": 18,
                "corrupted_removed": 0,
                "train_test_overlap_removed": 0,
            },
            "non_rgb_count": 0,
        },
        splits_dir / "dataset_summary.json",
    )
    return splits_dir


def main() -> None:
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="pet_smoke_") as tmp:
        tmp_dir = Path(tmp)
        splits_dir = create_synthetic_splits(tmp_dir)
        ckpt_path = PROJECT_ROOT / "outputs" / "checkpoints" / "resnet18_baseline_best.pth"

        cmds = [
            [py, "scripts/02_find_similar_breeds.py", "--splits-dir", str(splits_dir), "--arch", "resnet18", "--batch-size", "8", "--no-pretrained"],
            [py, "scripts/03_train_baseline.py", "--splits-dir", str(splits_dir), "--arch", "resnet18", "--epochs", "1", "--batch-size", "8", "--no-pretrained", "--no-amp"],
            [py, "scripts/04_evaluate_baseline.py", "--splits-dir", str(splits_dir), "--checkpoint", str(ckpt_path), "--batch-size", "8"],
            [py, "scripts/05_extract_features.py", "--splits-dir", str(splits_dir), "--checkpoint", str(ckpt_path), "--batch-size", "8"],
            [py, "scripts/06_generate_handoff_report.py", "--splits-dir", str(splits_dir), "--output-file", str(tmp_dir / "HANDOFF_SMOKE.md")],
        ]
        for cmd in cmds:
            print("Running:", " ".join(cmd))
            res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
            if res.returncode != 0:
                sys.exit(res.returncode)

    print("\n[冒烟测试通过] 全流程脚本均可正常执行！")


if __name__ == "__main__":
    main()
