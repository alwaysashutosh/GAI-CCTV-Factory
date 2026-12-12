"""Phase 6: Evaluate a YOLO model on the held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ensure_ultralytics_config_dir, resolve_device


def evaluate_model(weights: str, data_yaml: Path, split: str = "test", imgsz: int = 640, device: str = "auto") -> dict:
    ensure_ultralytics_config_dir(ROOT / ".ultralytics")
    from ultralytics import YOLO

    model = YOLO(weights)
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        device=resolve_device(device),
        verbose=False,
    )
    speed_ms = sum(metrics.speed.values()) if getattr(metrics, "speed", None) else 0.0
    return {
        "weights": str(weights),
        "split": split,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "total_ms_per_image": round(float(speed_ms), 2),
        "fps": round(1000.0 / speed_ms, 2) if speed_ms > 0 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO weights on dataset split.")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data-yaml", type=Path, default=Path("config/dataset.yaml"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    res = evaluate_model(args.weights, args.data_yaml, args.split, args.imgsz, args.device)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
