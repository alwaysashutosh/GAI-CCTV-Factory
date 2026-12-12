"""Phase 5: Validate YOLO detection dataset integrity and split isolation."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml


def validate_dataset(dataset_root: Path, data_yaml_path: Path) -> list[str]:
    """Validate images, labels, bounding boxes, class IDs, and cross-split leakage."""
    errors: list[str] = []
    if not data_yaml_path.exists():
        return [f"Missing data.yaml: {data_yaml_path}"]

    with data_yaml_path.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f) or {}

    names = data_cfg.get("names", {})
    if isinstance(names, list):
        valid_ids = set(range(len(names)))
    elif isinstance(names, dict):
        valid_ids = set(int(k) for k in names.keys())
    else:
        return ["Invalid 'names' field in data.yaml"]

    split_stems: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        if not img_dir.exists():
            errors.append(f"Missing image directory: {img_dir}")
            continue
        if not lbl_dir.exists():
            errors.append(f"Missing label directory: {lbl_dir}")
            continue

        stems: set[str] = set()
        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            stems.add(img_path.stem)
            img = cv2.imread(str(img_path))
            if img is None:
                errors.append(f"Unreadable image: {img_path}")

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                errors.append(f"Missing label file for {img_path.name}")
                continue

            for line_no, raw in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), start=1):
                raw = raw.strip()
                if not raw:
                    continue
                parts = raw.split()
                if len(parts) != 5:
                    errors.append(f"{lbl_path}:{line_no}: expected 5 columns, got {len(parts)}")
                    continue
                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = [float(v) for v in parts[1:]]
                except ValueError:
                    errors.append(f"{lbl_path}:{line_no}: non-numeric values")
                    continue
                if cls_id not in valid_ids:
                    errors.append(f"{lbl_path}:{line_no}: invalid class_id {cls_id}")
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(f"{lbl_path}:{line_no}: out-of-range normalized box {(xc, yc, w, h)}")
        split_stems[split] = stems

    # Check filename leakage across splits
    splits = list(split_stems.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = split_stems[splits[i]] & split_stems[splits[j]]
            if overlap:
                errors.append(f"Cross-split filename leakage between {splits[i]} and {splits[j]}: {sorted(overlap)[:5]}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate YOLO dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--data-yaml", type=Path, default=Path("config/dataset.yaml"))
    args = parser.parse_args()

    errs = validate_dataset(args.dataset, args.data_yaml)
    if errs:
        print(f"Validation FAILED with {len(errs)} error(s):")
        for e in errs[:30]:
            print(" -", e)
        return 1
    print("Dataset validation PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
