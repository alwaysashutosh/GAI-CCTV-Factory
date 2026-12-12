"""Phase 8: Transparent, configurable rule-based apple vs. orange classifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.config import (
    CLASSIFY_APPLE_MIN_LAB_A,
    CLASSIFY_GREEN_HUE_MAX,
    CLASSIFY_GREEN_HUE_MIN,
    CLASSIFY_GREEN_MAX_LAB_A,
    CLASSIFY_MIN_CONFIDENCE,
    CLASSIFY_MIN_EXTENT,
    CLASSIFY_MIN_MARGIN,
    CLASSIFY_MIN_MASK_PIXELS,
    CLASSIFY_MIN_SATURATION,
    CLASSIFY_MIN_SOLIDITY,
    CLASSIFY_ORANGE_HUE_MAX,
    CLASSIFY_ORANGE_HUE_MIN,
    CLASSIFY_ORANGE_MIN_LAB_B,
    CLASSIFY_ORANGE_MIN_SAT,
    CLASSIFY_RED_HUE_HIGH_MIN,
    CLASSIFY_RED_HUE_LOW_MAX,
    INCLUDE_GREEN_APPLE_RULE,
)
from src.features import CandidateFeatures


@dataclass(frozen=True)
class ClassificationResult:
    """Decision and explainable scoring breakdown for one candidate."""

    image_name: str
    candidate_id: int
    source_mask: str
    predicted_class: str  # "apple", "orange", or "unknown"
    confidence: float
    apple_score: float
    orange_score: float
    margin: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        """Return a flat dictionary for reporting."""
        return asdict(self)


def _is_red_hue(hue: float) -> bool:
    return hue <= CLASSIFY_RED_HUE_LOW_MAX or hue >= CLASSIFY_RED_HUE_HIGH_MIN


def _is_orange_hue(hue: float) -> bool:
    return CLASSIFY_ORANGE_HUE_MIN <= hue <= CLASSIFY_ORANGE_HUE_MAX


def _is_green_hue(hue: float) -> bool:
    return CLASSIFY_GREEN_HUE_MIN <= hue <= CLASSIFY_GREEN_HUE_MAX


def classify_candidate(
    features: CandidateFeatures,
    include_green_apple_rule: bool = INCLUDE_GREEN_APPLE_RULE,
    min_confidence: float = CLASSIFY_MIN_CONFIDENCE,
    min_margin: float = CLASSIFY_MIN_MARGIN,
) -> ClassificationResult:
    """Classify one candidate as 'apple', 'orange', or 'unknown' using explainable rules."""
    # 1. Plausibility and ambiguity gates: never force a class on degenerate or uncoloured regions.
    if features.mask_pixel_count < CLASSIFY_MIN_MASK_PIXELS:
        return ClassificationResult(
            image_name=features.image_name,
            candidate_id=features.candidate_id,
            source_mask=features.source_mask,
            predicted_class="unknown",
            confidence=0.0,
            apple_score=0.0,
            orange_score=0.0,
            margin=0.0,
            reason=f"Insufficient mask pixels ({features.mask_pixel_count} < {CLASSIFY_MIN_MASK_PIXELS})",
        )

    if features.mean_s < CLASSIFY_MIN_SATURATION:
        return ClassificationResult(
            image_name=features.image_name,
            candidate_id=features.candidate_id,
            source_mask=features.source_mask,
            predicted_class="unknown",
            confidence=0.0,
            apple_score=0.0,
            orange_score=0.0,
            margin=0.0,
            reason=f"Low saturation (mean_s={features.mean_s:.1f} < {CLASSIFY_MIN_SATURATION})",
        )

    if features.solidity < CLASSIFY_MIN_SOLIDITY or features.extent < CLASSIFY_MIN_EXTENT:
        return ClassificationResult(
            image_name=features.image_name,
            candidate_id=features.candidate_id,
            source_mask=features.source_mask,
            predicted_class="unknown",
            confidence=0.0,
            apple_score=0.0,
            orange_score=0.0,
            margin=0.0,
            reason=(
                f"Irregular sliver shape (solidity={features.solidity:.2f}, "
                f"extent={features.extent:.2f})"
            ),
        )

    # Supporting shape score in [0, 1]: both apples and oranges are fairly compact/round,
    # so shape reinforces real fruits over ragged noise without deciding apple vs. orange alone.
    shape_support = min(1.0, max(0.0, 0.5 * features.circularity + 0.5 * features.solidity))

    # 2. Apple evidence score (red-dominant baseline + optional green-apple extension).
    red_hue_hit = 1.0 if _is_red_hue(features.circular_mean_h) else 0.0
    if features.mean_a >= CLASSIFY_APPLE_MIN_LAB_A and features.mean_a > features.mean_b:
        lab_red_cue = 1.0
    elif features.mean_a >= CLASSIFY_APPLE_MIN_LAB_A - 3.0:
        lab_red_cue = 0.5
    else:
        lab_red_cue = 0.0

    red_apple_score = (
        0.45 * features.red_hue_ratio
        + 0.25 * red_hue_hit
        + 0.15 * lab_red_cue
        + 0.15 * shape_support
    )

    apple_score = red_apple_score
    apple_cue_label = "red-hue + LAB a*"
    if include_green_apple_rule:
        green_hue_hit = 1.0 if _is_green_hue(features.circular_mean_h) else 0.0
        lab_green_cue = 1.0 if features.mean_a <= CLASSIFY_GREEN_MAX_LAB_A else 0.0
        green_apple_score = (
            0.45 * features.green_hue_ratio
            + 0.25 * green_hue_hit
            + 0.15 * lab_green_cue
            + 0.15 * shape_support
        )
        if green_apple_score > apple_score:
            apple_score = green_apple_score
            apple_cue_label = "green-hue + low LAB a*"

    # 3. Orange evidence score (orange hue + high saturation + strong LAB b* yellowness + shape).
    orange_hue_hit = 1.0 if _is_orange_hue(features.circular_mean_h) else 0.0
    sat_cue = 1.0 if features.mean_s >= CLASSIFY_ORANGE_MIN_SAT else (
        0.4 if features.mean_s >= 135.0 else 0.0
    )
    lab_orange_cue = (
        1.0
        if (features.mean_b >= CLASSIFY_ORANGE_MIN_LAB_B and features.mean_b > features.mean_a + 15.0)
        else 0.0
    )
    orange_score = (
        0.30 * features.orange_hue_ratio
        + 0.20 * orange_hue_hit
        + 0.20 * sat_cue
        + 0.15 * lab_orange_cue
        + 0.15 * shape_support
    )

    apple_score = round(min(1.0, apple_score), 4)
    orange_score = round(min(1.0, orange_score), 4)
    margin = round(abs(apple_score - orange_score), 4)

    if apple_score >= orange_score:
        best_class = "apple"
        best_score = apple_score
        cue_note = apple_cue_label
    else:
        best_class = "orange"
        best_score = orange_score
        cue_note = "orange-hue + high sat + LAB b*"

    if best_score < min_confidence or margin < min_margin:
        return ClassificationResult(
            image_name=features.image_name,
            candidate_id=features.candidate_id,
            source_mask=features.source_mask,
            predicted_class="unknown",
            confidence=best_score,
            apple_score=apple_score,
            orange_score=orange_score,
            margin=margin,
            reason=(
                f"Ambiguous/low-confidence ({best_class}={best_score:.2f}, "
                f"margin={margin:.2f})"
            ),
        )

    return ClassificationResult(
        image_name=features.image_name,
        candidate_id=features.candidate_id,
        source_mask=features.source_mask,
        predicted_class=best_class,
        confidence=best_score,
        apple_score=apple_score,
        orange_score=orange_score,
        margin=margin,
        reason=f"Classified as {best_class} via {cue_note}",
    )


def classify_candidates(
    features_list: Sequence[CandidateFeatures],
    include_green_apple_rule: bool = INCLUDE_GREEN_APPLE_RULE,
    min_confidence: float = CLASSIFY_MIN_CONFIDENCE,
    min_margin: float = CLASSIFY_MIN_MARGIN,
) -> list[ClassificationResult]:
    """Classify a sequence of candidate feature objects."""
    return [
        classify_candidate(
            feat,
            include_green_apple_rule=include_green_apple_rule,
            min_confidence=min_confidence,
            min_margin=min_margin,
        )
        for feat in features_list
    ]


def export_classification_csv(
    results: Sequence[ClassificationResult],
    output_csv: str | Path,
) -> Path:
    """Save candidate classification results to CSV."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r.to_dict() for r in results])
    df.to_csv(out_path, index=False)
    return out_path
