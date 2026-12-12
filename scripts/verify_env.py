"""Phase 2 environment verification script."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repo root is on sys.path when executed directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ensure_ultralytics_config_dir, load_config, resolve_device, setup_logging


def main() -> int:
    ensure_ultralytics_config_dir(ROOT / ".ultralytics")
    cfg = load_config(ROOT / "config" / "default.yaml")
    logger = setup_logging(cfg["logging"]["level"], cfg["logging"]["format"])

    import cv2
    import matplotlib
    import numpy as np
    import pandas as pd
    import pytest
    import streamlit
    import torch
    import yaml

    logger.info("Python: %s", sys.version.split()[0])
    logger.info("OpenCV: %s | NumPy: %s | Pandas: %s", cv2.__version__, np.__version__, pd.__version__)
    logger.info("Matplotlib: %s | Streamlit: %s | PyYAML: %s | Pytest: %s",
                matplotlib.__version__, streamlit.__version__, yaml.__version__, pytest.__version__)
    logger.info("PyTorch: %s | CUDA available: %s", torch.__version__, torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("CUDA device: %s", torch.cuda.get_device_name(0))
    logger.info("Resolved compute device: %s", resolve_device(cfg.get("device", "auto")))

    from ultralytics import YOLO
    import ultralytics
    logger.info("Ultralytics: %s", ultralytics.__version__)

    # Verify reading a sample video frame-by-frame
    sample_video = ROOT / cfg["video"]["default_video"]
    cap = cv2.VideoCapture(str(sample_video))
    if not cap.isOpened():
        logger.error("Failed to open sample video: %s", sample_video)
        return 1
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        logger.error("Failed to read first frame from: %s", sample_video)
        return 1
    logger.info("Sample video read OK: %s frame shape=%s", sample_video.name, frame.shape)

    # Check if pretrained weights exist locally (or can load YOLO model)
    weights_path = ROOT / "models" / cfg["detection"]["model_path"]
    if weights_path.exists():
        model = YOLO(str(weights_path))
        logger.info("Loaded local YOLO weights: %s", weights_path)
    else:
        logger.info("Weights not yet in models/: %s (will download/cache when running Phase 4).", weights_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
