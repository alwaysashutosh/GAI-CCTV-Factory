"""End-to-end conveyor monitoring pipeline orchestrator."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd

from src.belt_speed import BeltSpeedEstimate, BeltSpeedEstimator
from src.calibration import CalibrationProfile, load_calibration_profile, uncalibrated_profile
from src.config import ensure_ultralytics_config_dir, load_config, setup_logging
from src.detector import ConveyorHybridDetector, YOLODetector
from src.object_counter import ObjectCounter
from src.object_speed import ObjectSpeedEstimate, ObjectSpeedEstimator
from src.preprocessing import (
    BackgroundCameraMonitor,
    build_roi_mask,
    resize_frame,
    resolve_roi_polygon,
)
from src.tracker import ByteTrackTracker, Track
from src.video_input import VideoReader
from src.visualization import draw_pipeline_overlay


@dataclass
class FramePipelineResult:
    """Per-frame structured outputs from the pipeline."""

    frame_idx: int
    timestamp_s: float
    annotated_frame: np.ndarray
    tracks: list[Track]
    total_count: int
    per_class_counts: dict[str, int]
    object_speeds: dict[int, ObjectSpeedEstimate]
    belt_estimate: BeltSpeedEstimate
    processing_fps: float
    latency_ms: float


def run_pipeline(
    video_path: str | Path,
    cfg: dict[str, Any],
    output_video_path: str | Path | None = None,
    output_metrics_csv: str | Path | None = None,
    output_summary_json: str | Path | None = None,
    sample_stride: int = 1,
    max_frames: int | None = None,
    calibration: CalibrationProfile | None = None,
    frame_callback: Callable[[FramePipelineResult], bool | None] | None = None,
) -> dict[str, Any]:
    """Run the full Guardex AI pipeline over *video_path* and return summary metrics."""
    ensure_ultralytics_config_dir()
    det_cfg = cfg["detection"]
    trk_cfg = cfg["tracking"]
    cnt_cfg = cfg["counting"]
    obj_spd_cfg = cfg["object_speed"]
    belt_cfg = cfg["belt_speed"]
    prep_cfg = cfg["preprocessing"]

    if calibration is None:
        calib_path = Path(cfg.get("calibration", {}).get("profile_path", ""))
        calibration = load_calibration_profile(calib_path) if calib_path.exists() else uncalibrated_profile()

    detector = YOLODetector(
        model_path=det_cfg["model_path"] if Path(det_cfg["model_path"]).exists() else Path("models") / det_cfg["model_path"],
        confidence_threshold=det_cfg["confidence_threshold"],
        iou_threshold=det_cfg["iou_threshold"],
        imgsz=det_cfg["imgsz"],
        device=cfg.get("device", "auto"),
        target_classes=det_cfg.get("target_classes"),
        exclude_classes=det_cfg.get("exclude_classes"),
    )
    tracker = ByteTrackTracker(
        track_high_thresh=trk_cfg["track_high_thresh"],
        track_low_thresh=trk_cfg["track_low_thresh"],
        new_track_thresh=trk_cfg["new_track_thresh"],
        track_buffer=trk_cfg["track_buffer"],
        match_thresh=trk_cfg["match_thresh"],
        history_length=trk_cfg["history_length"],
    )
    obj_speed_est = ObjectSpeedEstimator(
        calibration=calibration,
        min_track_frames=obj_spd_cfg["min_track_frames"],
        min_elapsed_s=obj_spd_cfg["min_elapsed_s"],
        smoothing_window=obj_spd_cfg["smoothing_window"],
        max_jump_m=obj_spd_cfg["max_jump_m"],
    )

    resize_w = cfg.get("video", {}).get("resize_width")
    rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    belt_states: dict[str, int] = {}
    valid_belt_speeds: list[float] = []

    with VideoReader(video_path, sample_interval=sample_stride, max_frames=max_frames) as reader:
        meta = reader.metadata
        eff_w = resize_w if (resize_w and resize_w > 0) else meta.width
        eff_h = int(round(meta.height * (eff_w / meta.width))) if eff_w != meta.width else meta.height

        roi_poly = resolve_roi_polygon(prep_cfg["roi_polygon_norm"], eff_w, eff_h)
        roi_mask = build_roi_mask((eff_h, eff_w), roi_poly)

        active_detector: YOLODetector | ConveyorHybridDetector = detector
        if det_cfg.get("mode", "yolo").lower() == "hybrid":
            active_detector = ConveyorHybridDetector(
                yolo_detector=detector,
                roi_polygon_px=roi_poly,
                frame_shape=(eff_h, eff_w),
                video_path=video_path,
            )

        line_start = (cnt_cfg["line_start_norm"][0] * eff_w, cnt_cfg["line_start_norm"][1] * eff_h)
        line_end = (cnt_cfg["line_end_norm"][0] * eff_w, cnt_cfg["line_end_norm"][1] * eff_h)
        tracker.exit_zone_y = max(line_start[1], line_end[1]) + 25.0
        counter = ObjectCounter(
            line_start=line_start,
            line_end=line_end,
            direction=cnt_cfg.get("direction", "up"),
            min_track_hits=cnt_cfg.get("min_track_hits", 1),
            min_crossing_gap_s=cnt_cfg.get("min_crossing_gap_s", 0.0),
        )

        cam_monitor = BackgroundCameraMonitor(roi_mask, max_shift_px=prep_cfg.get("max_camera_shift_px", 3.0))
        belt_axis = (
            (float((roi_poly[0][0] + roi_poly[1][0]) * 0.5), float((roi_poly[0][1] + roi_poly[1][1]) * 0.5)),
            (float((roi_poly[2][0] + roi_poly[3][0]) * 0.5), float((roi_poly[2][1] + roi_poly[3][1]) * 0.5)),
        )
        belt_est = BeltSpeedEstimator(
            roi_mask=roi_mask,
            belt_axis_px=belt_axis,
            calibration=calibration,
            object_mask_padding_px=belt_cfg["object_mask_padding_px"],
            min_features=belt_cfg["min_features"],
            min_inlier_ratio=belt_cfg["min_inlier_ratio"],
            stopped_speed_px_s=belt_cfg["stopped_speed_px_s"],
            slowing_ratio_thresh=belt_cfg["slowing_ratio_thresh"],
            smoothing_window=belt_cfg["smoothing_window"],
        )

        writer = None
        if output_video_path is not None:
            out_vp = Path(output_video_path)
            out_vp.parent.mkdir(parents=True, exist_ok=True)
            out_fps = (meta.fps / sample_stride) if meta.fps > 0 else 30.0
            writer = cv2.VideoWriter(str(out_vp), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (eff_w, eff_h))

        try:
            for pkt in reader:
                t0 = time.perf_counter()
                frame = resize_frame(pkt.image, resize_w)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                cam_motion = cam_monitor.update(gray)
                det_roi = roi_poly if det_cfg.get("filter_to_roi", True) else None
                detections = active_detector.detect(frame, roi_polygon_px=det_roi)
                tracks = tracker.update(detections, pkt.frame_idx, pkt.timestamp_s)
                counter.update(tracks, pkt.frame_idx, pkt.timestamp_s)
                obj_speeds = obj_speed_est.update_all(tracks)
                belt_res = belt_est.update(gray, pkt.timestamp_s, detections, camera_motion=cam_motion)

                dt_s = time.perf_counter() - t0
                lat_ms = dt_s * 1000.0
                proc_fps = (1.0 / dt_s) if dt_s > 0 else 0.0
                latencies_ms.append(lat_ms)

                belt_states[belt_res.state] = belt_states.get(belt_res.state, 0) + 1
                if belt_res.speed is not None:
                    valid_belt_speeds.append(belt_res.speed)

                annotated = draw_pipeline_overlay(
                    frame=frame,
                    roi_polygon_px=roi_poly,
                    line_start=line_start,
                    line_end=line_end,
                    tracks=tracks,
                    counter=counter,
                    object_speeds=obj_speeds,
                    belt_estimate=belt_res,
                    processing_fps=proc_fps,
                    latency_ms=lat_ms,
                    timestamp_s=pkt.timestamp_s,
                )

                if writer is not None:
                    writer.write(annotated)

                rows.append(
                    {
                        "frame_idx": pkt.frame_idx,
                        "timestamp_s": round(pkt.timestamp_s, 4),
                        "active_tracks": len(tracks),
                        "total_count": counter.total_count,
                        "belt_speed": round(belt_res.speed, 4) if belt_res.speed is not None else None,
                        "belt_unit": belt_res.unit,
                        "belt_state": belt_res.state,
                        "belt_confidence": belt_res.confidence,
                        "belt_features": belt_res.tracked_features,
                        "camera_shift_px": round(cam_motion.shift_px, 3),
                        "latency_ms": round(lat_ms, 2),
                    }
                )

                if frame_callback is not None:
                    res_obj = FramePipelineResult(
                        frame_idx=pkt.frame_idx,
                        timestamp_s=pkt.timestamp_s,
                        annotated_frame=annotated,
                        tracks=tracks,
                        total_count=counter.total_count,
                        per_class_counts=dict(counter.per_class_counts),
                        object_speeds=obj_speeds,
                        belt_estimate=belt_res,
                        processing_fps=proc_fps,
                        latency_ms=lat_ms,
                    )
                    if frame_callback(res_obj) is False:
                        break
        finally:
            if writer is not None:
                writer.release()

    if output_metrics_csv is not None and rows:
        csv_path = Path(output_metrics_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    valid_obj_speeds = [
        est.speed for est in obj_speed_est.latest_estimates.values() if est.valid and est.speed is not None
    ]
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    summary = {
        "video": str(video_path),
        "frames_processed": len(rows),
        "is_calibrated": calibration.calibrated,
        "speed_unit": "cm/s" if calibration.calibrated else "px/s",
        "total_count": counter.total_count,
        "per_class_counts": dict(counter.per_class_counts),
        "crossing_events": [
            {
                "track_id": e.track_id,
                "class_name": e.class_name,
                "frame_idx": e.frame_idx,
                "timestamp_s": round(e.timestamp_s, 3),
            }
            for e in counter.events
        ],
        "object_speed_summary": {
            "tracked_objects_with_valid_speed": len(valid_obj_speeds),
            "median_speed": round(float(np.median(valid_obj_speeds)), 3) if valid_obj_speeds else None,
        },
        "belt_speed_summary": {
            "states": belt_states,
            "median_speed": round(float(np.median(valid_belt_speeds)), 3) if valid_belt_speeds else None,
        },
        "performance": {
            "mean_latency_ms": round(mean_lat, 2),
            "mean_fps": round(1000.0 / mean_lat, 2) if mean_lat > 0 else 0.0,
        },
    }

    if output_summary_json is not None:
        json_path = Path(output_summary_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Guardex AI Conveyor Monitoring Pipeline.")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["yolo", "hybrid"], default=None)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out-video", type=Path, default=Path("outputs/pipeline_annotated.mp4"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/pipeline_metrics.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/pipeline_summary.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg["logging"]["level"], cfg["logging"]["format"])
    if args.weights:
        cfg["detection"]["model_path"] = args.weights
    if args.mode:
        cfg["detection"]["mode"] = args.mode

    video_path = args.video or Path(cfg["video"]["default_video"])
    summary = run_pipeline(
        video_path=video_path,
        cfg=cfg,
        output_video_path=args.out_video,
        output_metrics_csv=args.out_csv,
        output_summary_json=args.out_json,
        sample_stride=args.stride,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
