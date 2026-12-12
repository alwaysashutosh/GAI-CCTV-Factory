"""Configuration constants for the classical fruit detection pipeline."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_INPUT_DIR = PROJECT_ROOT / "Images-Input"
MIXED_IMAGES_DIR = IMAGES_INPUT_DIR / "mixed"
FRUITS360_APPLE_DIR = IMAGES_INPUT_DIR / "apple"
FRUITS360_ORANGE_DIR = IMAGES_INPUT_DIR / "orange"

DATASET_DIR = PROJECT_ROOT / "dataset"
DATASET_INPUT_DIR = DATASET_DIR / "input"
DATASET_VALIDATION_DIR = DATASET_DIR / "validation"
DATASET_TEST_DIR = DATASET_DIR / "test"
GROUND_TRUTH_CSV = DATASET_DIR / "ground_truth.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MASKS_DIR = OUTPUTS_DIR / "masks"
INTERMEDIATE_DIR = OUTPUTS_DIR / "intermediate"
ANNOTATED_DIR = OUTPUTS_DIR / "annotated"
REPORTS_DIR = OUTPUTS_DIR / "reports"
DATASET_SUMMARY_CSV = REPORTS_DIR / "dataset_summary.csv"
FRUITS360_SUMMARY_CSV = REPORTS_DIR / "fruits360_summary.csv"

# Supported OpenCV still-image extensions (case-insensitive)
SUPPORTED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
ALL_CANDIDATE_IMAGE_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS + (".avif",)
