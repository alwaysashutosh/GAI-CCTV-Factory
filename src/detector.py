"""Ultralytics YOLO object detection wrapper for conveyor monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.config import ensure_ultralytics_config_dir, resolve_device
from src.preprocessing import build_roi_mask, point_in_roi


@dataclass
class Detection:
    """Single object detection in pixel coordinates."""

    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    center_xy: tuple[float, float]
    contact_xy: tuple[float, float]  # bottom-center ground-plane approximation


class YOLODetector:
    """Configurable wrapper around Ultralytics YOLO models."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n.pt",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
        target_classes: Sequence[int | str] | None = None,
        exclude_classes: Sequence[int | str] | None = None,
    ) -> None:
        ensure_ultralytics_config_dir()
        from ultralytics import YOLO

        self.model_path = str(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = resolve_device(device)
        self.model = YOLO(self.model_path)
        self.names: dict[int, str] = dict(self.model.names)
        self.target_class_ids = self._resolve_target_classes(target_classes)
        self.exclude_class_ids = self._resolve_target_classes(exclude_classes) or set()

    def _resolve_target_classes(self, target_classes: Sequence[int | str] | None) -> set[int] | None:
        if not target_classes:
            return None
        name_to_id = {v.lower(): k for k, v in self.names.items()}
        resolved: set[int] = set()
        for item in target_classes:
            if isinstance(item, int):
                resolved.add(item)
            elif str(item).lower() in name_to_id:
                resolved.add(name_to_id[str(item).lower()])
        return resolved or None

    def detect(
        self,
        frame: np.ndarray,
        roi_polygon_px: np.ndarray | None = None,
    ) -> list[Detection]:
        """Run detection on a BGR frame and optionally filter to detections inside *roi_polygon_px*."""
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        detections: list[Detection] = []
        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            if int(cls_id) in self.exclude_class_ids:
                continue
            if self.target_class_ids is not None and int(cls_id) not in self.target_class_ids:
                continue

            cx = float((x1 + x2) * 0.5)
            cy = float((y1 + y2) * 0.5)
            contact_x = cx
            contact_y = float(y2)

            if roi_polygon_px is not None and len(roi_polygon_px) >= 3:
                # Accept detection if either its center or bottom-center contact lies inside the conveyor ROI
                if not (point_in_roi(cx, cy, roi_polygon_px) or point_in_roi(contact_x, contact_y, roi_polygon_px)):
                    continue

            cls_name = self.names.get(int(cls_id), str(cls_id))
            detections.append(
                Detection(
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=cls_name,
                    center_xy=(cx, cy),
                    contact_xy=(contact_x, contact_y),
                )
            )
        return detections


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _box_overlap_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_inner = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_inner


class ConveyorHybridDetector:
    """Combines YOLO detections with fixed-camera conveyor foreground segmentation.

    Recovers non-COCO objects (boxes, cases, notebooks) and far/transparent jars inside
    the conveyor ROI by comparing against an empty-belt median reference, while retaining
    YOLO class labels where available.
    """

    def __init__(
        self,
        yolo_detector: YOLODetector,
        roi_polygon_px: np.ndarray,
        frame_shape: tuple[int, int],
        video_path: str | Path | None = None,
        n_bg_samples: int = 35,
    ) -> None:
        self.yolo = yolo_detector
        self.height, self.width = frame_shape
        self.roi_polygon_px = roi_polygon_px

        raw_mask = build_roi_mask((self.height, self.width), roi_polygon_px)
        # Shrink slightly horizontally to keep dark belt side rails outside foreground diff
        self.inner_mask = cv2.erode(raw_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))
        self._belt_widths_by_y = self._compute_belt_widths()
        self._bg_lab: np.ndarray | None = None
        if video_path is not None:
            self.fit_background(video_path, n_samples=n_bg_samples)

    def _compute_belt_widths(self) -> np.ndarray:
        widths = np.sum(self.inner_mask > 0, axis=1).astype(np.float32)
        return np.maximum(widths, 30.0)

    def fit_background(self, video_path: str | Path, n_samples: int = 35) -> None:
        """Build empty-belt median LAB image from evenly spaced frames."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return
        indices = np.linspace(0, total - 1, min(n_samples, total), dtype=int)
        frames = []
        try:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, f = cap.read()
                if ret and f is not None:
                    if f.shape[1] != self.width or f.shape[0] != self.height:
                        f = cv2.resize(f, (self.width, self.height), interpolation=cv2.INTER_AREA)
                    frames.append(f)
        finally:
            cap.release()

        if frames:
            bg_bgr = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
            self._bg_lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    def _detect_foreground(self, frame: np.ndarray) -> list[Detection]:
        if self._bg_lab is None:
            return []

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff_l = np.abs(lab[:, :, 0] - self._bg_lab[:, :, 0])
        diff_ab = np.hypot(lab[:, :, 1] - self._bg_lab[:, :, 1], lab[:, :, 2] - self._bg_lab[:, :, 2])
        grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        edge_mag = cv2.GaussianBlur(grad, (5, 5), 0)

        fg = (
            ((diff_ab > 10.5) | ((diff_l > 24.0) & (edge_mag > 18.0)) | (diff_l > 38.0))
            & (self.inner_mask > 0)
        ).astype(np.uint8) * 255

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)))

        # Iteratively split tall merged foreground components along horizontal valley rows (up to 2 passes)
        strength = diff_l + 1.5 * diff_ab
        for _ in range(2):
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
            did_split = False
            for i in range(1, num_labels):
                x, y, bw, bh, area = stats[i]
                cy = y + 0.5 * bh
                belt_w = float(self._belt_widths_by_y[int(np.clip(round(cy), 0, self.height - 1))])
                if bh > max(68.0, 1.30 * belt_w) and bw >= 0.40 * belt_w:
                    roi_lbl = labels[y : y + bh, x : x + bw] == i
                    row_counts = np.sum(roi_lbl, axis=1)
                    row_strength = np.mean(strength[y : y + bh, x : x + bw] * roi_lbl, axis=1)
                    lo, hi = int(0.22 * bh), int(0.78 * bh)
                    if hi > lo + 4:
                        score_row = row_counts[lo:hi] * (row_strength[lo:hi] + 1.0)
                        split_r = lo + int(np.argmin(score_row))
                        y_cut_1 = max(y, y + split_r - 1)
                        y_cut_2 = min(y + bh, y + split_r + 2)
                        fg[y_cut_1:y_cut_2, x : x + bw] = 0
                        did_split = True
            if not did_split:
                break

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg)
        fg_dets: list[Detection] = []
        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            cy = y + 0.5 * bh
            y_idx = int(np.clip(round(cy), 0, self.height - 1))
            belt_w = float(self._belt_widths_by_y[y_idx])

            y_frac = max(0.15, cy / self.height)
            min_area = int(700 * (y_frac ** 1.4))
            if area < min_area or bw < 18 or bh < 16:
                continue
            # Reject skinny side-rail slivers hugging the ROI border
            if bw < 0.48 * belt_w or (bw / max(1, bh)) < 0.42:
                continue

            x1, y1, x2, y2 = float(x), float(y), float(x + bw), float(y + bh)
            cx = 0.5 * (x1 + x2)
            fg_dets.append(
                Detection(
                    xyxy=(x1, y1, x2, y2),
                    confidence=0.60,
                    class_id=99,
                    class_name="item",
                    center_xy=(cx, cy),
                    contact_xy=(cx, y2),
                )
            )
        return fg_dets

    def detect(
        self,
        frame: np.ndarray,
        roi_polygon_px: np.ndarray | None = None,
    ) -> list[Detection]:
        """Run YOLO + foreground fusion inside ROI."""
        roi = self.roi_polygon_px if roi_polygon_px is None else roi_polygon_px
        yolo_dets = self.yolo.detect(frame, roi_polygon_px=roi)
        fg_dets = self._detect_foreground(frame)

        # Keep all YOLO detections, and add non-overlapping foreground detections
        merged = list(yolo_dets)
        for fg in fg_dets:
            overlapped = any(
                _box_iou(fg.xyxy, yd.xyxy) >= 0.35 or _box_overlap_ratio(fg.xyxy, yd.xyxy) >= 0.55
                for yd in yolo_dets
            )
            if not overlapped:
                merged.append(fg)
        return merged
