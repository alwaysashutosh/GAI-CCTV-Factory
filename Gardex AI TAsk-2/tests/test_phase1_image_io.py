"""Unit tests for Phase 1 image I/O, validation, and inspection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.image_io import inspect_directory, inspect_image, list_image_files, load_bgr_image, save_image
from src.visualization import save_sample_grid


def test_load_bgr_image_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.png"
    with pytest.raises(FileNotFoundError):
        load_bgr_image(missing)


def test_load_bgr_image_empty_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError):
        load_bgr_image(empty_file)


def test_inspect_image_valid_and_unsupported(tmp_path: Path) -> None:
    valid_path = tmp_path / "sample.png"
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    save_image(valid_path, img)

    meta_ok = inspect_image(valid_path, root_dir=tmp_path)
    assert meta_ok.readable is True
    assert meta_ok.width == 80
    assert meta_ok.height == 60
    assert meta_ok.channels == 3
    assert meta_ok.dtype == "uint8"

    avif_path = tmp_path / "fake.avif"
    avif_path.write_bytes(b"\x00\x00\x00\x1cftypavif")
    meta_bad = inspect_image(avif_path, root_dir=tmp_path)
    assert meta_bad.readable is False
    assert meta_bad.width is None
    assert "AVIF" in meta_bad.error_reason

    renamed_avif = tmp_path / "renamed.png"
    renamed_avif.write_bytes(b"\x00\x00\x00\x1cftypavif")
    meta_renamed = inspect_image(renamed_avif, root_dir=tmp_path)
    assert meta_renamed.readable is False
    assert "AVIF container bytes" in meta_renamed.error_reason


def test_list_and_inspect_directory_and_sample_grid(tmp_path: Path) -> None:
    img1 = np.full((50, 50, 3), 255, dtype=np.uint8)
    save_image(tmp_path / "a.png", img1)
    (tmp_path / "b.avif").write_bytes(b"not-readable")

    files = list_image_files(tmp_path)
    assert [f.name for f in files] == ["a.png", "b.avif"]

    records = inspect_directory(tmp_path)
    assert len(records) == 2
    assert records[0]["readable"] is True
    assert records[1]["readable"] is False

    grid_out = tmp_path / "out" / "grid.png"
    saved = save_sample_grid(files, grid_out, cols=2)
    assert saved.exists()
    grid_img = cv2.imread(str(saved))
    assert grid_img is not None and grid_img.size > 0
