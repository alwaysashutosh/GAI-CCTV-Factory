"""Phase 5: Prepare non-redundant frame candidates and organize YOLO dataset splits by source video."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def extract_candidate_frames(
    video_path: Path,
    out_dir: Path,
    min_interval_frames: int = 15,
    min_diff_score: float = 2.0,
    max_frames: int = 120,
) -> list[Path]:
    """Extract visually distinct frames from *video_path* avoiding near-duplicate adjacent frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    saved: list[Path] = []
    prev_small: np.ndarray | None = None
    frame_idx = 0

    try:
        while len(saved) < max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame_idx % min_interval_frames == 0:
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 160))
                diff_score = float(np.mean(cv2.absdiff(small, prev_small))) if prev_small is not None else 999.0
                if diff_score >= min_diff_score:
                    out_file = out_dir / f"{video_path.stem}_f{frame_idx:05d}.jpg"
                    cv2.imwrite(str(out_file), frame)
                    saved.append(out_file)
                    prev_small = small
            frame_idx += 1
    finally:
        cap.release()
    return saved


def organize_yolo_dataset_by_video(
    annotated_dir: Path,
    dataset_root: Path,
    train_prefixes: list[str],
    val_prefixes: list[str],
    test_prefixes: list[str],
) -> dict[str, int]:
    """Organize exported CVAT/Roboflow YOLO images+labels into train/val/test without session leakage."""
    counts = {"train": 0, "val": 0, "test": 0}
    for split in counts:
        (dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    img_exts = {".jpg", ".jpeg", ".png"}
    for img_path in sorted(annotated_dir.rglob("*")):
        if img_path.suffix.lower() not in img_exts:
            continue
        lbl_path = img_path.with_suffix(".txt")
        if not lbl_path.exists():
            candidate = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
            if candidate.exists():
                lbl_path = candidate

        name = img_path.name
        split = None
        if any(name.startswith(p) for p in train_prefixes):
            split = "train"
        elif any(name.startswith(p) for p in val_prefixes):
            split = "val"
        elif any(name.startswith(p) for p in test_prefixes):
            split = "test"
        if split is None:
            continue

        shutil.copy2(img_path, dataset_root / "images" / split / img_path.name)
        if lbl_path.exists():
            shutil.copy2(lbl_path, dataset_root / "labels" / split / f"{img_path.stem}.txt")
        counts[split] += 1

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract candidate frames for CVAT/Roboflow annotation.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/videos/input"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/annotation_candidates"))
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--min-diff", type=float, default=1.5)
    parser.add_argument("--max-per-video", type=int, default=80)
    args = parser.parse_args()

    total = 0
    for vp in sorted(args.input_dir.glob("*.mp4")):
        files = extract_candidate_frames(
            vp,
            args.out_dir / vp.stem,
            min_interval_frames=args.interval,
            min_diff_score=args.min_diff,
            max_frames=args.max_per_video,
        )
        print(f"{vp.name}: extracted {len(files)} distinct frames -> {args.out_dir / vp.stem}")
        total += len(files)
    print(f"Total candidate frames: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
