"""Planar homography calibration between image coordinates and conveyor-plane metres."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import yaml


@dataclass
class CalibrationProfile:
    """Holds planar homography matrix and calibration status."""

    calibrated: bool
    image_points_px: np.ndarray | None = None
    world_points_m: np.ndarray | None = None
    homography_matrix: np.ndarray | None = None
    notes: str = ""

    def image_to_world(self, points_px: Sequence[tuple[float, float]] | np.ndarray) -> np.ndarray:
        """Transform N×2 image points (u, v) into N×2 conveyor-plane coordinates (X, Y) in metres.

        Raises RuntimeError if no homography is calibrated.
        """
        if not self.calibrated or self.homography_matrix is None:
            raise RuntimeError("Plane homography is not calibrated; cannot convert pixels to metres.")
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(pts, self.homography_matrix)
        return warped.reshape(-1, 2)

    def image_point_to_world(self, x: float, y: float) -> tuple[float, float]:
        """Transform a single image point (x, y) into conveyor-plane (X, Y) in metres."""
        res = self.image_to_world([(x, y)])
        return float(res[0, 0]), float(res[0, 1])

    def displacement_m(self, p1_px: tuple[float, float], p2_px: tuple[float, float]) -> float:
        """Compute Euclidean distance in metres on the conveyor plane between two image points."""
        world = self.image_to_world([p1_px, p2_px])
        return float(np.linalg.norm(world[1] - world[0]))

    def image_to_world_cm(self, points_px: Sequence[tuple[float, float]] | np.ndarray) -> np.ndarray:
        """Transform N×2 image points (u, v) into N×2 conveyor-plane coordinates (X, Y) in centimetres."""
        return self.image_to_world(points_px) * 100.0

    def displacement_cm(self, p1_px: tuple[float, float], p2_px: tuple[float, float]) -> float:
        """Compute Euclidean distance in centimetres on the conveyor plane between two image points."""
        return self.displacement_m(p1_px, p2_px) * 100.0


def compute_homography(
    image_points_px: Sequence[Sequence[float]],
    world_points_m: Sequence[Sequence[float]],
) -> np.ndarray:
    """Compute 3×3 planar homography mapping image (u, v) -> world (X, Y) metres."""
    src = np.asarray(image_points_px, dtype=np.float64)
    dst = np.asarray(world_points_m, dtype=np.float64)
    if src.shape[0] < 4 or dst.shape[0] < 4 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError("At least 4 matching 2D image and world point pairs are required.")

    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        raise ValueError("cv2.findHomography failed to solve a valid homography.")
    return H


def build_calibration_profile(
    image_points_px: Sequence[Sequence[float]],
    world_points_m: Sequence[Sequence[float]],
    notes: str = "",
) -> CalibrationProfile:
    """Build a calibrated CalibrationProfile from >=4 point correspondences."""
    H = compute_homography(image_points_px, world_points_m)
    return CalibrationProfile(
        calibrated=True,
        image_points_px=np.asarray(image_points_px, dtype=np.float64),
        world_points_m=np.asarray(world_points_m, dtype=np.float64),
        homography_matrix=H,
        notes=notes,
    )


def uncalibrated_profile(notes: str = "Physical conveyor dimensions not provided.") -> CalibrationProfile:
    """Return an explicitly uncalibrated profile."""
    return CalibrationProfile(calibrated=False, notes=notes)


def load_calibration_profile(path: str | Path) -> CalibrationProfile:
    """Load calibration profile from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return uncalibrated_profile(f"Calibration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not data.get("calibrated", False):
        return uncalibrated_profile(data.get("notes", "Calibration disabled in profile."))

    img_pts = data.get("image_points_px")
    world_pts_m = data.get("world_points_m")
    world_pts_cm = data.get("world_points_cm")
    if world_pts_m is None and world_pts_cm is not None:
        world_pts_m = (np.asarray(world_pts_cm, dtype=np.float64) / 100.0).tolist()
    if not img_pts or not world_pts_m:
        return uncalibrated_profile("Missing image_points_px or world_points_cm / world_points_m in calibration YAML.")

    return build_calibration_profile(img_pts, world_pts_m, notes=data.get("notes", ""))


def save_calibration_profile(profile: CalibrationProfile, path: str | Path) -> Path:
    """Save a CalibrationProfile to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "calibrated": bool(profile.calibrated),
        "notes": profile.notes,
        "image_points_px": profile.image_points_px.tolist() if profile.image_points_px is not None else None,
        "world_points_m": profile.world_points_m.tolist() if profile.world_points_m is not None else None,
    }
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return out_path
