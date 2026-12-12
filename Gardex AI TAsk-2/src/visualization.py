"""Visualization helpers for inspecting dataset samples and pipeline outputs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from src.detection import CandidateRegion


def save_sample_grid(
    image_paths: Sequence[Path],
    output_path: str | Path,
    titles: Sequence[str] | None = None,
    cols: int = 3,
    figsize_per_cell: tuple[float, float] = (5.0, 4.0),
) -> Path:
    """Render readable images (and placeholders for unreadable ones) into a Matplotlib grid."""
    if not image_paths:
        raise ValueError("image_paths must not be empty.")

    count = len(image_paths)
    cols = max(1, min(cols, count))
    rows = (count + cols - 1) // cols

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * figsize_per_cell[0], rows * figsize_per_cell[1]),
        squeeze=False,
    )

    for idx, img_path in enumerate(image_paths):
        ax = axes[idx // cols][idx % cols]
        title = titles[idx] if titles is not None and idx < len(titles) else img_path.name
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            placeholder = np.full((240, 320, 3), 235, dtype=np.uint8)
            ax.imshow(placeholder)
            ax.text(
                160,
                120,
                f"Unreadable by OpenCV:\n{img_path.name}",
                ha="center",
                va="center",
                fontsize=10,
                color="crimson",
                weight="bold",
            )
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            title = f"{title}\n({bgr.shape[1]}x{bgr.shape[0]})"

        ax.set_title(title, fontsize=10)
        ax.axis("off")

    # Hide unused subplot cells when image count does not fill the last row.
    for idx in range(count, rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_file


def draw_contour_candidates(
    bgr_image: np.ndarray,
    candidates: Sequence["CandidateRegion"],
    output_path: str | Path | None = None,
) -> np.ndarray:
    """Draw candidate contours, bounding boxes, centroids, and ID/area/circularity labels."""
    canvas = bgr_image.copy()
    palette = {
        "apple_mask": (0, 0, 255),     # Red in BGR
        "orange_mask": (0, 165, 255),  # Orange in BGR
    }
    for cand in candidates:
        color = palette.get(cand.source_mask, (255, 0, 255))
        cv2.drawContours(canvas, [cand.contour], -1, color, 2)
        x, y, w, h = cand.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

        cx, cy = int(round(cand.centroid[0])), int(round(cand.centroid[1]))
        cv2.circle(canvas, (cx, cy), 4, (255, 255, 0), -1)

        prefix = "A" if cand.source_mask == "apple_mask" else "O"
        label = f"#{cand.candidate_id}({prefix}) A={int(round(cand.area))} C={cand.circularity:.2f}"
        label_y = max(18, y - 6)
        cv2.putText(
            canvas,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_file), canvas)
    return canvas
