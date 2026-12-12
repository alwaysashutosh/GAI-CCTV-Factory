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

# Phase 2: Preprocessing parameters
# Resize very high-resolution images so morphology kernels and area thresholds scale predictably.
MAX_IMAGE_SIDE = 1280
# Modest odd Gaussian kernel smooths sensor/peel noise without erasing fruit boundaries.
GAUSSIAN_BLUR_KERNEL = (5, 5)
GAUSSIAN_BLUR_SIGMA_X = 0.0
PREPROCESS_INTERMEDIATE_DIR = INTERMEDIATE_DIR / "phase2_preprocessing"

# Phase 3: Colour segmentation thresholds (OpenCV HSV: H in [0, 179], S,V in [0, 255])
# Red wraps around H=0/179 in OpenCV HSV, so red apples use two hue ranges.
# S >= 75 excludes low-saturation white/gray backgrounds; V >= 45 excludes dark/black backgrounds.
APPLE_RED_HSV_RANGES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((0, 75, 45), (8, 255, 255)),
    ((168, 75, 45), (179, 255, 255)),
)

# Orange fruit HSV range (calibrated from hue valley between red apples and green apples).
ORANGE_HSV_RANGES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((9, 85, 50), (26, 255, 255)),
)

# Optional green-apple HSV range (kept disabled in the initial two-colour baseline per guide).
INCLUDE_GREEN_APPLE_MASK = False
APPLE_GREEN_HSV_RANGES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((28, 55, 45), (65, 255, 255)),
)

# Optional LAB colour refinement (OpenCV LAB: L, a*, b* in [0, 255], neutral a*=128, b*=128).
USE_LAB_REFINEMENT = False
APPLE_RED_LAB_RANGE: tuple[tuple[int, int, int], tuple[int, int, int]] = (
    (20, 142, 115),
    (255, 255, 220),
)
ORANGE_LAB_RANGE: tuple[tuple[int, int, int], tuple[int, int, int]] = (
    (30, 130, 155),
    (255, 210, 255),
)

SEGMENTATION_INTERMEDIATE_DIR = INTERMEDIATE_DIR / "phase3_masks"

# Phase 4: Morphological cleaning parameters (kernel sizes scale with min(height, width))
# Elliptical kernels preserve circular fruit contours better than rectangular kernels.
MORPH_KERNEL_SHAPE = "ellipse"
MORPH_OPEN_MIN_SIDE_RATIO = 0.007
MORPH_OPEN_MIN_KERNEL = 3
MORPH_OPEN_MAX_KERNEL = 9
MORPH_CLOSE_MIN_SIDE_RATIO = 0.012
MORPH_CLOSE_MIN_KERNEL = 5
MORPH_CLOSE_MAX_KERNEL = 13
MORPH_OPEN_ITERATIONS = 1
MORPH_CLOSE_ITERATIONS = 1
MORPHOLOGY_INTERMEDIATE_DIR = INTERMEDIATE_DIR / "phase4_morphology"

# Phase 5: Contour & connected-component filtering limits
# Area limits scale with image area so tiny speckles are removed while merged clusters remain for watershed.
MIN_CONTOUR_AREA_PX = 350
MIN_CONTOUR_AREA_RATIO = 0.001
MAX_CONTOUR_AREA_RATIO = 0.85
CONTOUR_INTERMEDIATE_DIR = INTERMEDIATE_DIR / "phase5_contours"

# Phase 6: Distance transform & watershed parameters
# Fill only tiny pinholes (<0.08% of image area) so inter-fruit gaps remain open for separation.
WATERSHED_TINY_HOLE_RATIO = 0.0008
WATERSHED_DIST_BLUR_KERNEL = (5, 5)
WATERSHED_LOCAL_MAX_WINDOW = 15
WATERSHED_REL_DIST_THRESHOLD = 0.42
WATERSHED_MIN_PEAK_DIST_PX = 14.0
WATERSHED_PEAK_SEPARATION_FACTOR = 0.82
WATERSHED_SEED_RADIUS_PX = 5
WATERSHED_BG_DILATE_KERNEL = 3
WATERSHED_BG_DILATE_ITERATIONS = 1
WATERSHED_INTERMEDIATE_DIR = INTERMEDIATE_DIR / "phase6_watershed"

# Phase 7: Feature extraction defaults
FEATURES_REPORT_CSV = REPORTS_DIR / "phase7_features.csv"

# Phase 8: Rule-based apple vs. orange classification thresholds
CLASSIFY_MIN_MASK_PIXELS = 250
# Below S=85, hue becomes unstable under neutral lighting/glare -> return 'unknown'.
CLASSIFY_MIN_SATURATION = 85.0
# Extreme slivers/fragments (very low solidity or extent) are rejected as 'unknown'.
CLASSIFY_MIN_SOLIDITY = 0.35
CLASSIFY_MIN_EXTENT = 0.20
# Minimum winning score and score margin required to assign 'apple' or 'orange' instead of 'unknown'.
CLASSIFY_MIN_CONFIDENCE = 0.70
CLASSIFY_MIN_MARGIN = 0.15

# Colour-rule thresholds (OpenCV HSV & LAB)
CLASSIFY_RED_HUE_LOW_MAX = 8.0
CLASSIFY_RED_HUE_HIGH_MIN = 168.0
CLASSIFY_ORANGE_HUE_MIN = 11.0
CLASSIFY_ORANGE_HUE_MAX = 25.0
CLASSIFY_ORANGE_MIN_SAT = 165.0
CLASSIFY_ORANGE_MIN_LAB_B = 175.0
CLASSIFY_APPLE_MIN_LAB_A = 148.0

# Optional green-apple rule (disabled in initial two-colour baseline).
INCLUDE_GREEN_APPLE_RULE = False
CLASSIFY_GREEN_HUE_MIN = 28.0
CLASSIFY_GREEN_HUE_MAX = 65.0
CLASSIFY_GREEN_MAX_LAB_A = 126.0

CLASSIFICATION_REPORT_CSV = REPORTS_DIR / "phase8_classification.csv"

# Phase 9: End-to-end detection reconciliation, filtering, and reporting
# Reject tiny slivers (<0.4% image area) and giant background floods (>50% image area).
MIN_DETECTION_AREA_RATIO = 0.004
MAX_DETECTION_AREA_RATIO = 0.50
# Overlap/IoU thresholds to prevent double counting across masks and watershed fragments.
DUPLICATE_IOU_THRESHOLD = 0.35
DUPLICATE_CONTAINMENT_THRESHOLD = 0.65
FRAGMENT_CONTAINMENT_THRESHOLD = 0.45
FRAGMENT_IOU_THRESHOLD = 0.25
FRAGMENT_MIN_CIRCULARITY = 0.60
FRAGMENT_MAX_AREA_RATIO = 0.55

DETECTIONS_CSV = REPORTS_DIR / "detections.csv"
DETECTIONS_JSON = REPORTS_DIR / "detections.json"
DETECTION_SUMMARY_CSV = REPORTS_DIR / "detection_summary.csv"
DETECTION_SUMMARY_JSON = REPORTS_DIR / "detection_summary.json"
DETECTION_FEATURES_CSV = REPORTS_DIR / "detection_features.csv"

# Phase 10: Evaluation outputs
EVALUATION_RESULTS_CSV = REPORTS_DIR / "evaluation_results.csv"
EVALUATION_SUMMARY_JSON = REPORTS_DIR / "evaluation_summary.json"
FRUITS360_EVAL_CSV = REPORTS_DIR / "fruits360_evaluation.csv"

