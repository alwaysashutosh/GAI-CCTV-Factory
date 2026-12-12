"""Phase 6: Fine-tune Ultralytics YOLO from pretrained weights on a validated custom dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ensure_ultralytics_config_dir, resolve_device
from training.validate_dataset import validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on human-verified conveyor dataset.")
    parser.add_argument("--data-yaml", type=Path, default=Path("config/dataset.yaml"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/dataset"))
    parser.add_argument("--weights", type=str, default="models/yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=0.005)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--project", type=str, default="outputs/training")
    parser.add_argument("--name", type=str, default="guardex_yolo11n")
    args = parser.parse_args()

    errs = validate_dataset(args.dataset_root, args.data_yaml)
    if errs:
        print("Refusing to train: dataset validation failed:")
        for e in errs[:20]:
            print(" -", e)
        return 1

    ensure_ultralytics_config_dir(ROOT / ".ultralytics")
    from ultralytics import YOLO

    device = resolve_device(args.device)
    model = YOLO(args.weights)
    results = model.train(
        data=str(args.data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        patience=args.patience,
        optimizer="AdamW",
        device=device,
        project=args.project,
        name=args.name,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        scale=0.3,
        fliplr=0.5,
    )
    print("Training complete:", results.save_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
