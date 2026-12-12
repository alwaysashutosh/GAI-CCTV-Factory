"""Phase 6: Compare pretrained vs fine-tuned YOLO models on held-out footage/test split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.detector import YOLODetector
from src.preprocessing import resolve_roi_polygon
from src.video_input import VideoReader


def profile_on_video(weights: str, video_path: Path, roi_norm: list[list[float]], stride: int = 2) -> dict:
    det = YOLODetector(model_path=weights, confidence_threshold=0.25, iou_threshold=0.45)
    times = []
    det_counts = []
    classes: Counter[str] = Counter()

    with VideoReader(video_path, sample_interval=stride) as reader:
        meta = reader.metadata
        roi_poly = resolve_roi_polygon(roi_norm, meta.width, meta.height)
        for pkt in reader:
            t0 = time.perf_counter()
            ds = det.detect(pkt.image, roi_polygon_px=roi_poly)
            times.append(time.perf_counter() - t0)
            det_counts.append(len(ds))
            for d in ds:
                classes[d.class_name] += 1

    mean_t = sum(times) / len(times) if times else 0.0
    return {
        "weights": weights,
        "frames": len(times),
        "mean_dets_per_frame": round(sum(det_counts) / len(det_counts), 3) if det_counts else 0.0,
        "zero_det_frames": sum(1 for c in det_counts if c == 0),
        "fps": round(1.0 / mean_t, 2) if mean_t > 0 else 0.0,
        "classes": dict(classes.most_common()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare pretrained vs fine-tuned YOLO models on video.")
    parser.add_argument("--pretrained", type=str, default="models/yolo11n.pt")
    parser.add_argument("--finetuned", type=str, required=True)
    parser.add_argument("--video", type=Path, default=Path("data/videos/input/VID_20261211_162938795.mp4"))
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config()
    roi_norm = cfg["preprocessing"]["roi_polygon_norm"]
    report = {
        "video": str(args.video),
        "pretrained": profile_on_video(args.pretrained, args.video, roi_norm, args.stride),
        "finetuned": profile_on_video(args.finetuned, args.video, roi_norm, args.stride),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
