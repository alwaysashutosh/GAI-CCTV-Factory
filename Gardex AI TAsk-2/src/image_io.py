"""Image I/O and Phase 1 inspection helpers built on OpenCV."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src.config import ALL_CANDIDATE_IMAGE_EXTENSIONS, SUPPORTED_IMAGE_EXTENSIONS


@dataclass(frozen=True)
class ImageMetadata:
    """Structured metadata captured while inspecting an image file."""

    filename: str
    relative_path: str
    extension: str
    file_size_bytes: int
    readable: bool
    width: int | None
    height: int | None
    channels: int | None
    dtype: str | None
    error_reason: str


def list_image_files(
    input_path: str | Path,
    extensions: Iterable[str] = ALL_CANDIDATE_IMAGE_EXTENSIONS,
    recursive: bool = False,
) -> list[Path]:
    """Return sorted image file paths from a file or directory."""
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")

    allowed = {ext.lower() for ext in extensions}
    if target.is_file():
        if target.suffix.lower() not in allowed:
            raise ValueError(f"Unsupported file extension '{target.suffix}' for {target}")
        return [target]

    iterator = target.rglob("*") if recursive else target.iterdir()
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in allowed]
    return sorted(files, key=lambda p: p.as_posix().lower())


def load_bgr_image(path: str | Path) -> np.ndarray:
    """Load an image as a non-empty 3-channel BGR uint8 array via OpenCV."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    image = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(
            f"OpenCV could not decode image (unsupported format, corrupt file, or empty): {file_path}"
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape} for {file_path}")
    return image


def inspect_image(path: str | Path, root_dir: str | Path | None = None) -> ImageMetadata:
    """Inspect a single image file without raising on decode failures."""
    file_path = Path(path)
    rel_path = (
        file_path.relative_to(Path(root_dir)).as_posix()
        if root_dir is not None
        else file_path.as_posix()
    )
    ext = file_path.suffix.lower()

    if not file_path.exists() or not file_path.is_file():
        return ImageMetadata(
            filename=file_path.name,
            relative_path=rel_path,
            extension=ext,
            file_size_bytes=0,
            readable=False,
            width=None,
            height=None,
            channels=None,
            dtype=None,
            error_reason="File not found",
        )

    size_bytes = file_path.stat().st_size
    raw = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.size == 0:
        header = b""
        try:
            with file_path.open("rb") as fh:
                header = fh.read(16)
        except OSError:
            pass

        if b"ftypavif" in header or ext not in SUPPORTED_IMAGE_EXTENSIONS:
            reason = (
                f"AVIF container bytes detected (extension {ext}); unsupported by OpenCV {cv2.__version__} imread"
                if b"ftypavif" in header
                else f"Unsupported by OpenCV {cv2.__version__} imread ({ext})"
            )
        else:
            reason = "Failed to decode or empty image"
        return ImageMetadata(
            filename=file_path.name,
            relative_path=rel_path,
            extension=ext,
            file_size_bytes=size_bytes,
            readable=False,
            width=None,
            height=None,
            channels=None,
            dtype=None,
            error_reason=reason,
        )

    height, width = raw.shape[:2]
    channels = 1 if raw.ndim == 2 else int(raw.shape[2])
    return ImageMetadata(
        filename=file_path.name,
        relative_path=rel_path,
        extension=ext,
        file_size_bytes=size_bytes,
        readable=True,
        width=int(width),
        height=int(height),
        channels=channels,
        dtype=str(raw.dtype),
        error_reason="",
    )


def inspect_directory(
    directory: str | Path,
    root_dir: str | Path | None = None,
    recursive: bool = False,
) -> list[dict[str, object]]:
    """Inspect all candidate images in a directory and return serializable records."""
    files = list_image_files(directory, recursive=recursive)
    base = Path(root_dir) if root_dir is not None else Path(directory)
    return [asdict(inspect_image(file_path, root_dir=base)) for file_path in files]


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """Save a non-empty NumPy image to disk, creating parent directories."""
    if image is None or image.size == 0:
        raise ValueError("Cannot save an empty image.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), image)
    if not ok:
        raise IOError(f"OpenCV failed to write image to: {out_path}")
    return out_path
