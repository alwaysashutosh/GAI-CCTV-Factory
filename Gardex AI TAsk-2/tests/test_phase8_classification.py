"""Unit tests for Phase 8 rule-based fruit classification."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.classification import classify_candidate, classify_candidates, export_classification_csv
from src.features import CandidateFeatures


def _make_features(**overrides: object) -> CandidateFeatures:
    defaults: dict[str, object] = {
        "image_name": "synthetic.png",
        "candidate_id": 1,
        "source_mask": "apple_mask",
        "area": 20000.0,
        "perimeter": 520.0,
        "x": 10,
        "y": 10,
        "width": 160,
        "height": 160,
        "aspect_ratio": 1.0,
        "circularity": 0.90,
        "solidity": 0.95,
        "extent": 0.78,
        "mask_pixel_count": 20000,
        "circular_mean_h": 179.0,
        "median_h": 178.0,
        "mean_s": 185.0,
        "median_s": 190.0,
        "mean_v": 165.0,
        "median_v": 170.0,
        "red_hue_ratio": 0.95,
        "orange_hue_ratio": 0.04,
        "green_hue_ratio": 0.0,
        "mean_l": 110.0,
        "median_l": 112.0,
        "mean_a": 175.0,
        "median_a": 178.0,
        "mean_b": 155.0,
        "median_b": 156.0,
    }
    defaults.update(overrides)
    return CandidateFeatures(**defaults)


def test_classify_red_apple_and_orange() -> None:
    red_apple = _make_features(circular_mean_h=179.2, red_hue_ratio=0.96, mean_a=174.0, mean_b=154.0)
    res_apple = classify_candidate(red_apple)
    assert res_apple.predicted_class == "apple"
    assert res_apple.confidence >= 0.80

    orange = _make_features(
        source_mask="orange_mask",
        circular_mean_h=18.2,
        red_hue_ratio=0.01,
        orange_hue_ratio=0.98,
        mean_s=210.0,
        mean_a=145.0,
        mean_b=192.0,
    )
    res_orange = classify_candidate(orange)
    assert res_orange.predicted_class == "orange"
    assert res_orange.confidence >= 0.85


def test_ambiguous_low_saturation_and_sliver_return_unknown() -> None:
    low_sat = _make_features(mean_s=40.0)
    assert classify_candidate(low_sat).predicted_class == "unknown"

    sliver = _make_features(solidity=0.25, extent=0.15)
    assert classify_candidate(sliver).predicted_class == "unknown"

    # Pale yellow patch on a bi-color apple: orange hue, but low saturation & low LAB b*
    pale_patch = _make_features(
        source_mask="orange_mask",
        area=1500.0,
        circularity=0.45,
        solidity=0.70,
        extent=0.45,
        mask_pixel_count=1500,
        circular_mean_h=15.0,
        red_hue_ratio=0.02,
        orange_hue_ratio=0.92,
        mean_s=130.0,
        mean_a=142.0,
        mean_b=162.0,
    )
    assert classify_candidate(pale_patch).predicted_class == "unknown"


def test_optional_green_apple_rule_and_csv_export(tmp_path: Path) -> None:
    green_apple = _make_features(
        circular_mean_h=38.0,
        red_hue_ratio=0.0,
        orange_hue_ratio=0.0,
        green_hue_ratio=0.94,
        mean_s=155.0,
        mean_a=114.0,
        mean_b=162.0,
    )
    # Disabled in two-colour baseline -> unknown
    assert classify_candidate(green_apple, include_green_apple_rule=False).predicted_class == "unknown"
    # Enabled -> apple
    res_green = classify_candidate(green_apple, include_green_apple_rule=True)
    assert res_green.predicted_class == "apple"

    results = classify_candidates([green_apple])
    out_csv = export_classification_csv(results, tmp_path / "cls.csv")
    df = pd.read_csv(out_csv)
    assert len(df) == 1
    assert df.loc[0, "predicted_class"] == "unknown"
