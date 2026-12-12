"""Integration tests for dataset validation and the end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from src.config import load_config
from src.pipeline import run_pipeline
from training.validate_dataset import validate_dataset


def test_validate_dataset_passes_and_catches_leakage(tmp_path: Path):
    ds = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        (ds / "images" / split).mkdir(parents=True)
        (ds / "labels" / split).mkdir(parents=True)
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(ds / "images" / split / f"{split}_001.jpg"), img)
        (ds / "labels" / split / f"{split}_001.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"names": {0: "jar", 1: "box"}}), encoding="utf-8")

    assert validate_dataset(ds, data_yaml) == []

    # Introduce cross-split filename leakage
    cv2.imwrite(str(ds / "images" / "test" / "train_001.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))
    (ds / "labels" / "test" / "train_001.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    errs = validate_dataset(ds, data_yaml)
    assert any("leakage" in e.lower() for e in errs)


def test_pipeline_end_to_end_smoke(tmp_path: Path):
    sample_video = Path("data/videos/input/VID_20261211_162938795.mp4")
    weights = Path("models/yolo11n.pt")
    if not sample_video.exists() or not weights.exists():
        return

    cfg = load_config("config/default.yaml")
    out_v = tmp_path / "out.mp4"
    out_csv = tmp_path / "metrics.csv"
    out_json = tmp_path / "summary.json"

    summary = run_pipeline(
        video_path=sample_video,
        cfg=cfg,
        output_video_path=out_v,
        output_metrics_csv=out_csv,
        output_summary_json=out_json,
        sample_stride=10,
        max_frames=10,
    )
    assert summary["frames_processed"] == 10
    assert summary["is_calibrated"] is False
    assert summary["speed_unit"] == "px/s"
    assert out_v.exists() and out_v.stat().st_size > 0
    assert out_csv.exists()
    assert out_json.exists()
