"""Configuration and logging helpers for Guardex AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch
import yaml

DEFAULT_CONFIG_PATH = Path("config/default.yaml")


def ensure_ultralytics_config_dir(base_dir: str | Path = ".ultralytics") -> Path:
    """Ensure YOLO_CONFIG_DIR points to a writable workspace directory before importing ultralytics."""
    cfg_dir = Path(base_dir).resolve()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))
    return cfg_dir


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from *path* (defaults to ``config/default.yaml``)."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device string (``cuda`` or ``cpu``) from config preference."""
    req = (requested or "auto").lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        logging.getLogger(__name__).warning(
            "CUDA requested but torch.cuda.is_available() is False; falling back to CPU."
        )
        return "cpu"
    return req


def setup_logging(level: str = "INFO", fmt: str | None = None) -> logging.Logger:
    """Configure root logging once and return the package logger."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    log_format = fmt or "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logging.basicConfig(level=log_level, format=log_format, force=False)
    logger = logging.getLogger("guardex")
    logger.setLevel(log_level)
    return logger
