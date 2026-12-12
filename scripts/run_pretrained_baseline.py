"""Phase 4: Run pretrained YOLO11n detection baseline and save annotated outputs + metrics."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ensure_ultralytics_config_dir, load_config, setup_logging
from src.detector import Detection, YOLODetector
from src.preprocessing import build_contact_sheet, render_roi_overlay, resolve_roi_polygon
from src.video_input import VideoReader


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    vis = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.xyxy]
        cx, cy = [int(round(v)) for v in det.center_xy]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 200, 255), -1)
        cv2.putText(vis, label, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return vis


def run_on_video(
    video_path: Path,
    out_video_path: Path,
    out_sheet_path: Path,
    detector: YOLODetector,
    roi_norm: list[list[float]],
    sample_stride: int = 1,
) -> dict:
    class_counts: Counter[str] = Counter()
    det_per_frame: list[int] = []
    infer_times: list[float] = []
    sheet_samples: list[tuple[np.ndarray, str]] = []

    with VideoReader(video_path, sample_interval=sample_stride) as reader:
        meta = reader.metadata
        roi_poly = resolve_roi_polygon(roi_norm, meta.width, meta.height)
        out_fps = meta.fps / sample_stride if meta.fps > 0 else 30.0
        out_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            (meta.width, meta.height),
        )

        sample_capture_indices = set(np.linspace(0, max(meta.frame_count - 1, 0), 9, dtype=int).tolist())
        # Snap to nearest multiple of sample_stride
        sample_capture_indices = {int(i // sample_stride * sample_stride) for i in sample_capture_indices}

        try:
            for pkt in reader:
                t0 = time.perf_counter()
                dets = detector.detect(pkt.image, roi_polygon_px=roi_poly)
                dt = time.perf_counter() - t0
                infer_times.append(dt)

                det_per_frame.append(len(dets))
                for d in dets:
                    class_counts[d.class_name] += 1

                vis = render_roi_overlay(pkt.image, roi_poly, alpha=0.12)
                vis = draw_detections(vis, dets)
                cv2.putText(
                    vis,
                    f"Frame {pkt.frame_idx} | t={pkt.timestamp_s:.2f}s | dets={len(dets)}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                writer.write(vis)

                if pkt.frame_idx in sample_capture_indices:
                    sheet_samples.append((vis, f"#{pkt.frame_idx} ({len(dets)} dets)"))
        finally:
            writer.release()

    if sheet_samples:
        build_contact_sheet(sheet_samples, out_sheet_path)

    mean_dt = float(np.mean(infer_times)) if infer_times else 0.0
    return {
        "video": video_path.name,
        "frames_processed": len(infer_times),
        "sample_stride": sample_stride,
        "mean_inference_ms": round(mean_dt * 1000.0, 2),
        "inference_fps": round(1.0 / mean_dt, 2) if mean_dt > 0 else 0.0,
        "mean_dets_per_frame": round(float(np.mean(det_per_frame)) if det_per_frame else 0.0, 3),
        "zero_det_frames": int(sum(1 for c in det_per_frame if c == 0)),
        "class_counts": dict(class_counts.most_common()),
        "output_video": str(out_video_path),
        "output_sheet": str(out_sheet_path),
    }


def main() -> int:
    ensure_ultralytics_config_dir(ROOT / ".ultralytics")
    cfg = load_config(ROOT / "config" / "default.yaml")
    setup_logging(cfg["logging"]["level"], cfg["logging"]["format"])

    det_cfg = cfg["detection"]
    detector = YOLODetector(
        model_path=ROOT / "models" / det_cfg["model_path"],
        confidence_threshold=det_cfg["confidence_threshold"],
        iou_threshold=det_cfg["iou_threshold"],
        imgsz=det_cfg["imgsz"],
        device=cfg.get("device", "auto"),
    )

    roi_norm = cfg["preprocessing"]["roi_polygon_norm"]
    # Run stride=2 (30fps effective on 60fps video) for fast baseline evaluation + full visual video
    summary = run_on_video(
        video_path=ROOT / cfg["video"]["default_video"],
        out_video_path=ROOT / "outputs" / "pretrained_detection.mp4",
        out_sheet_path=ROOT / "outputs" / "contact_sheets" / "pretrained_detection_contact_sheet.jpg",
        detector=detector,
        roi_norm=roi_norm,
        sample_stride=2,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
