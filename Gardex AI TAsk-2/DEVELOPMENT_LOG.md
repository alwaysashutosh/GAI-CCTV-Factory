# Development Log — Classical Computer Vision Fruit Detection

## Phase 1 — Dataset Download, Inspection & Project Setup (Completed)

### 1. External Dataset Downloaded (Fruits-360 `Training`)
- **Source**: `https://github.com/fruits-360/fruits-360-100x100/tree/main/Training`
- **License**: `CC BY-SA 4.0` (Mihai Oltean), saved to `Images-Input/FRUITS_360_LICENSE.txt`.
- **Downloaded Separately**:
  - `Images-Input/apple/`: 30 apple varieties, 16,571 total images (`100x100`, isolated on white background).
  - `Images-Input/orange/`: 6 orange varieties (`Orange 1`, `Orange 2`, `Orange 3`, `orange 4`, `Orange 5`, `Orange peeled 1`), 4,035 total images (`100x100`, isolated on white background).
- **Suitability Note**: Fruits-360 contains single isolated `100x100` fruits on white backgrounds (`Orange 2`–`Orange 5` and `Orange peeled 1` also vary widely into darker/brownish or peeled appearances). It is useful for supplementary single-fruit colour/feature checks, while `Images-Input/mixed/` (copied into `dataset/input`, `dataset/validation`, `dataset/test`) represents the multi-fruit detection task.

### 2. Mixed Input Image Inspection (`Images-Input/mixed/`)
| File | Split | OpenCV Readable | Dimensions | Channels | Ground Truth (Apples / Oranges / Total) |
|---|---|---|---|---|---|
| `1.png` | `input` | Yes | 1441 x 821 | 4 (BGRA) | 5 / 6 / 11 |
| `2.png` | `input` | Yes | 766 x 797 | 4 (BGRA) | 8 / 8 / 16 |
| `3.png` | `validation` | Yes | 930 x 682 | 4 (BGRA) | 10 / 13 / 23 |
| `4.png` | `test` | Yes | 947 x 723 | 4 (BGRA) | 14 / 5 / 19 (visible; heavy overlap) |
| `5.png` | `input` | Yes | 892 x 715 | 4 (BGRA) | 5 / 2 / 7 (+1 edge sliver) |
| `6.avif` -> `6.png` | `validation` | Yes (decoded PNG in `dataset/validation/6.png`; original `Images-Input/mixed/6.png` still has AVIF container bytes) | 475 x 740 | 3 (BGR) | 32 / 0 / 32 (apples only, ~9 border-cropped) |
| `7.jpg` | `test` | Yes | 2592 x 3456 | 3 (BGR) | 3 / 5 / 8 (visible; occluded slivers) |

### 3. Conditions That Will Challenge Segmentation & Classification
1. **AVIF container bytes inside renamed `Images-Input/mixed/6.png`**: Renaming `.avif` to `.png` kept the `ftypavif` header, so `cv2.imread` cannot open `Images-Input/mixed/6.png` directly. `src/image_io.py` detects `ftypavif` headers and reports a clear error, while `dataset/validation/6.png` holds a genuine PNG copy decoded via `ffmpeg` (leaving the original user file untouched).
2. **4-channel PNGs (`1.png`–`5.png`)**: `cv2.imread(..., IMREAD_UNCHANGED)` reports 4 channels; `load_bgr_image()` uses `cv2.IMREAD_COLOR` to normalize to 3-channel BGR.
3. **Green & yellow/bi-color apples (`1.png`, `3.png`, `4.png`, `5.png`, `6.avif`, `7.jpg`)**: Initial red-only HSV rules will miss green and yellow apples unless green/yellow apple ranges are added carefully after the baseline.
4. **Touching & packed fruits (`2.png`, `3.png`, `4.png`, `6.avif`)**: Require distance transform + watershed separation.
5. **Warm/cluttered backgrounds & shadows (`4.png`, `7.jpg`)**: Wooden crate, wicker basket, and patterned tablecloth share warm orange/brown hues with fruits and create harsh shadows/highlights.
6. **High resolution (`7.jpg` at 2592x3456)**: Requires aspect-preserving resizing in Phase 2 so morphology kernels and area thresholds behave consistently.

### 4. Verification
- `python main.py --phase 1 --input dataset --recursive`: All 7 split images in `dataset/` (`input`, `validation`, `test`) are readable; generated `outputs/reports/dataset_summary.csv`, `outputs/reports/fruits360_summary.csv`, `outputs/intermediate/phase1_mixed_samples.png`, and `outputs/intermediate/phase1_fruits360_samples.png`.
- `python -m pytest -v`: **4 passed in 21.66s** (`tests/test_phase1_image_io.py`).

---

## Phase 2 — Image Preprocessing (Completed)

### 1. Implementation
- Added preprocessing parameters to `src/config.py`: `MAX_IMAGE_SIDE = 1280`, `GAUSSIAN_BLUR_KERNEL = (5, 5)`, `GAUSSIAN_BLUR_SIGMA_X = 0.0`.
- Created `src/preprocessing.py` with `validate_bgr_image()`, `resize_preserving_aspect()` (`cv2.INTER_AREA`), `apply_gaussian_blur()`, `preprocess_image()`, and `save_preprocessing_visualizations()`.
- Original BGR images are kept unmodified; HSV and LAB conversions are computed from the resized, modestly blurred BGR image.
- Added `--phase 2` support in `main.py` writing `outputs/reports/phase2_preprocessing_summary.csv` and per-image `original`, `blurred`, `hsv_vis`, and `lab_vis` outputs in `outputs/intermediate/phase2_preprocessing/`.

### 2. Visual Observations
- `1.png` (`1441x821` -> `1280x729`, scale `0.8883`) and `7.jpg` (`2592x3456` -> `960x1280`, scale `0.3704`) downscaled cleanly while preserving aspect ratio; smaller images (`2.png`–`6.png`) stayed at native resolution (`scale = 1.0`).
- `(5, 5)` Gaussian blur softened citrus peel texture and noise without blurring fruit boundaries.
- In `1.png`, HSV Saturation (`S`) clearly separates all fruits from the low-saturation white background, while Hue (`H`) and LAB `a*` distinguish red apples, green apples, and oranges.
- In `7.jpg`, the wicker basket and tablecloth share warm orange/brown hues and moderate saturation with the fruits, and direct sunlight causes specular highlights (`V` near 255, local `S` drop) on two oranges.

### 3. Verification
- `python main.py --phase 2`: Processed all 7/7 dataset images (`status=ok`, 4 saved artifacts each).
- `python -m pytest -v`: **8 passed in 13.71s** (`tests/test_phase1_image_io.py`, `tests/test_phase2_preprocessing.py`).

---

## Phase 3 — Fruit Colour Masks (Completed)

### 1. Implementation
- Added configurable HSV and optional LAB thresholds in `src/config.py`:
  - `APPLE_RED_HSV_RANGES`: two wrap-around red ranges `((0, 75, 45), (8, 255, 255))` and `((168, 75, 45), (179, 255, 255))`.
  - `ORANGE_HSV_RANGES`: `((9, 85, 50), (26, 255, 255))`.
  - `INCLUDE_GREEN_APPLE_MASK = False` (kept disabled for the initial two-colour baseline per guide) and `USE_LAB_REFINEMENT = False` (configurable cue).
- Implemented `src/segmentation.py` (`build_range_mask`, `create_colour_masks`, `render_mask_overlay`, `save_segmentation_masks`).
- Added `--phase 3` in `main.py`, saving `outputs/masks/apple_mask_*.png`, `outputs/masks/orange_mask_*.png`, `outputs/masks/combined_mask_*.png`, `outputs/intermediate/phase3_masks/*_mask_overlay.png`, and `outputs/reports/phase3_segmentation_summary.csv`.

### 2. Visual Observations & Documented Limitations
- **Simple scenes (`1.png`, `2.png`, `5.png`)**:
  - `1.png`: Red apples (`10.90%`) and oranges (`28.33%`) are covered well, with minor warm shadow bleeding between adjacent fruits. Green apples are excluded as expected by the two-colour baseline.
  - `2.png`: All 8 red apples (`37.68%`) and 8 oranges (`35.08%`) are cleanly separated from the white background; yellowish patches near apple stems fall into the orange hue range (`H=9..26`), creating interior holes in the red apple mask.
  - `5.png`: Black wood background (`V <= 35`) is completely excluded (`0` false positives); red apples and oranges are isolated, while green apples await the green-apple rule.
- **Background false positives & hue overlap (`3.png`, `4.png`, `6.png`, `7.jpg`)**:
  - `3.png` & `6.png`: Yellow skin on bi-color apples and yellow apples overlaps `ORANGE_HSV_RANGES` (`H=9..26`), fragmenting bi-color apples across both masks.
  - `4.png`: Warm wooden crate edges produce false positives in the orange mask.
  - `7.jpg`: Warm wicker basket, patterned tablecloth, and deep orange shadows shifting toward red cause `93.09%` combined foreground coverage (heavy background false positives).

### 3. Verification
- `python main.py --phase 3`: Generated masks and overlays for all 7/7 dataset images.
- `python -m pytest -v`: **11 passed in 12.31s** (`tests/test_phase1_image_io.py`, `tests/test_phase2_preprocessing.py`, `tests/test_phase3_segmentation.py`).

---

## Phase 4 — Clean Masks with Morphology (Completed)

### 1. Implementation
- Added resolution-relative morphology parameters in `src/config.py`:
  - Elliptical kernels (`MORPH_KERNEL_SHAPE = "ellipse"`), chosen to preserve rounded fruit contours.
  - Opening kernel: `0.7%` of `min(H, W)` clamped to odd `[3, 9]` (`3` on `6.png`, `5` on `1.png`–`5.png`, `7` on `7.jpg`).
  - Closing kernel: `1.2%` of `min(H, W)` clamped to odd `[5, 13]` (`7` on `6.png`, `9` on `1.png`–`5.png`, `13` on `7.jpg`).
- Added `compute_relative_kernel_size()`, `clean_binary_mask()`, `clean_segmentation_masks()` (cleans apple & orange masks separately before combining), `count_mask_components()`, and `save_morphology_comparison()` in `src/segmentation.py`.
- Wired `--phase 4` in `main.py`, saving `outputs/masks/cleaned_*_mask_*.png`, `outputs/intermediate/phase4_morphology/*_before_after.png`, and `outputs/reports/phase4_morphology_summary.csv`.

### 2. Visual & Quantitative Observations
- Small isolated specks dropped sharply across every image:
  - `1.png`: Apple CCs `75 -> 7` (tiny `72 -> 4`), Orange CCs `67 -> 13` (tiny `58 -> 6`).
  - `2.png`: Apple CCs `83 -> 7` (tiny `77 -> 4`), Orange CCs `29 -> 19` (tiny `15 -> 5`), eliminating thin rim artifacts while preserving pinched necks between touching fruits.
  - `5.png`: Apple CCs `24 -> 7` (tiny `19 -> 3`), Orange CCs `29 -> 12` (tiny `22 -> 5`).
  - `3.png`, `4.png`, `6.png`, `7.jpg`: Tiny noise components reduced by 85%–95% (e.g., `7.jpg` Apple tiny `607 -> 31`, Orange tiny `366 -> 15`).
- Remaining limitations: Closing (`close=9`) on `3.png`'s dense combined mask bridged a few narrow 2–3px gaps (`CC=9 -> 1`), confirming that Phase 6 watershed separation is required for touching fruits; large interior yellow patches inside bi-color apples remain larger than the modest closing kernel.

### 3. Verification
- `python main.py --phase 4`: Processed all 7/7 dataset images and saved before-and-after comparisons.
- `python -m pytest -v`: **15 passed in 13.70s** (`tests/test_phase1_image_io.py` through `tests/test_phase4_morphology.py`).

---

## Phase 5 — Connected Components & Contours (Completed)

### 1. Implementation
- Added configurable area bounds in `src/config.py`: `MIN_CONTOUR_AREA_PX = 350`, `MIN_CONTOUR_AREA_RATIO = 0.001` (`0.1%` of image area), `MAX_CONTOUR_AREA_RATIO = 0.85` (keeps merged multi-fruit clusters intact for Phase 6 watershed).
- Created `src/detection.py` with `CandidateRegion`, `compute_area_bounds()`, `extract_contours_from_mask()`, `extract_candidate_regions()`, and `candidates_to_records()`.
- Added `draw_contour_candidates()` in `src/visualization.py` and `--phase 5` in `main.py`, saving debug overlays to `outputs/intermediate/phase5_contours/*_contours.png`, `outputs/reports/phase5_contour_summary.csv`, and `outputs/reports/phase5_candidates.csv`.

### 2. Visual & Quantitative Observations
- Tiny noise contours were filtered across all 7 images (e.g., `1.png`: 20 raw → 5 accepted; `2.png`: 25 → 8; `5.png`: 18 → 9; `3.png`: 37 → 13; `7.jpg`: 121 → 22).
- Separated oranges in `5.png` produced clean single candidates (`#8(O)` area `18894.5`, circularity `0.8964`; `#9(O)` area `18738.5`, circularity `0.8900`).
- Touching fruits merged into single multi-fruit contours (`1.png` `#1(A)` & `#2(O)`, `2.png` `#1(A)` & `#2(O)` with low circularity `0.23–0.42`), confirming Phase 6 watershed separation is needed next.
- Yellow patches inside red/bi-color apples produced nested or overlapping `orange_mask` candidates (`2.png`, `5.png`, `3.png`), confirming Phase 7–9 feature classification and duplicate-reconciliation rules are needed later.

### 3. Verification
- `python main.py --phase 5`: Processed all 7/7 dataset images and exported 90 structured candidate records.
- `python -m pytest -v`: **17 passed in 11.02s** (`tests/test_phase1_image_io.py` through `tests/test_phase5_contours.py`).

---

## Phase 6 — Distance Transform & Watershed Separation (Completed)

### 1. Implementation
- Added configurable watershed parameters in `src/config.py`: `WATERSHED_TINY_HOLE_RATIO = 0.0008`, `WATERSHED_DIST_BLUR_KERNEL = (5, 5)`, `WATERSHED_LOCAL_MAX_WINDOW = 15`, `WATERSHED_REL_DIST_THRESHOLD = 0.42`, `WATERSHED_MIN_PEAK_DIST_PX = 14.0`, `WATERSHED_PEAK_SEPARATION_FACTOR = 0.82`, `WATERSHED_SEED_RADIUS_PX = 5`, `WATERSHED_BG_DILATE_KERNEL = 3`, `WATERSHED_BG_DILATE_ITERATIONS = 1`.
- Implemented `src/watershed.py` (`fill_small_interior_holes`, `compute_distance_transform`, `find_fruit_center_markers`, `run_watershed_on_mask`, `segment_watershed_candidates`, `save_watershed_debug_visualizations`).
- Key design fixes verified on real images:
  - Per-component distance-transform local-maxima selection with geometric radius NMS (`peak_separation_factor = 0.82`) avoids dropping smaller fruits near larger clusters while suppressing duplicate peaks inside one fruit.
  - Adaptive seed radius (`max(5, min(18, 0.30 * r))`) spans small stem pits so seeds are not trapped by stem-edge gradients.
  - Background pixels outside `filled_u8` are masked to `(0, 0, 0)` before `cv2.watershed` so background (`label = 1`) cannot flood inward across specular highlights; watershed boundaries (`-1`) and background (`1`) are explicitly excluded from fruit regions, and region area uses exact foreground pixel counts (`np.count_nonzero`).
- Added `--phase 6` in `main.py` saving separate `markers`, `boundaries`, `regions`, and `summary` debug images per class (and combined mask) in `outputs/intermediate/phase6_watershed/`, plus `outputs/reports/phase6_watershed_summary.csv` and `outputs/reports/phase6_watershed_candidates.csv`.

### 2. Visual Observations & Separate vs. Combined Evaluation
- **Touching-fruit separation improved substantially over contour-only Phase 5**:
  - `1.png` oranges: `4` contours → `8` watershed regions (all 6 oranges cleanly separated with areas `38,723–48,557`, plus 2 small green-apple edge fragments).
  - `2.png` apples: `1` merged contour → `10` regions (all 8 red apples separated, with 1 apple partially split near its yellow stem hole); `2.png` oranges: `7` contours → `17` regions (all 8 oranges separated cleanly with areas `18,657–27,475`, plus yellow apple patches).
  - `5.png`: Separated oranges remain single clean regions (`18,249` and `18,193` px).
  - `3.png`: Oranges `3` contours → `20` watershed regions (separating dense touching clusters).
- **Separate vs. combined mask**:
  - On `2.png`, `combined_mask` (`ws_combined_total = 16`) fills interior yellow patches inside bi-color apples and separates all 4 rows cleanly in `03_regions`.
  - However, on `1.png` (`5` vs `13`), `4.png` (`4` vs `28`), and `7.jpg` (`3` vs `33`), `combined_mask` merges apples, oranges, and warm background into huge blobs where smaller fruits are suppressed. Therefore, keeping **separate class masks** (with Phase 9 duplicate/IoU reconciliation) is much safer across varied scenes.
- **Known limitations**:
  - Substantial 3D overlap (`4.png` wooden crate, `7.jpg` wicker basket) and large stem-pit/yellow-patch holes (`1.png` left red apple, `3.png` bi-color apples) do not reveal true hidden boundaries, causing partial splits or merged background regions that cannot be solved by watershed alone.

### 3. Verification
- `python main.py --phase 6`: Processed all 7/7 dataset images and saved separate debug visualizations for markers, boundaries, and regions.
- `python -m pytest -v`: **20 passed in 8.57s** (`tests/test_phase1_image_io.py` through `tests/test_phase6_watershed.py`).

---

## Phase 7 — Candidate Feature Extraction (Completed)

### 1. Implementation
- Created `src/features.py` with `CandidateFeatures`, `extract_candidate_features()`, `extract_features_for_candidates()`, and `export_features_csv()`.
- Features extracted per candidate strictly inside the rasterized region mask (excluding bounding-box background pixels):
  - **Geometry**: `area`, `perimeter`, `width`, `height`, `aspect_ratio`, `circularity` (`4*pi*area/perimeter^2`), `solidity` (`contour_area / hull_area`), `extent` (`area / bbox_area`), `mask_pixel_count`.
  - **HSV (wrap-around aware)**: `circular_mean_h` (circular mean in `[0, 180)` so wrap-around red pixels at `H~2` and `H~176` average to red rather than cyan), `median_h`, `mean_s`/`median_s`, `mean_v`/`median_v`, plus `red_hue_ratio`, `orange_hue_ratio`, and `green_hue_ratio`.
  - **LAB**: `mean_l`/`median_l`, `mean_a`/`median_a`, `mean_b`/`median_b`.
- All divisions and degenerate/empty contours are safely guarded (returning `0.0` without `NaN` or `ZeroDivisionError`).
- Added `--phase 7` in `main.py` exporting `outputs/reports/phase7_features.csv` and `outputs/reports/phase7_feature_summary.csv`.

### 2. Observed Feature Patterns (`phase7_features.csv`)
- **Oranges (`1.png`, `2.png`, `5.png`)**: `circular_mean_h = 16.3–20.0`, `orange_hue_ratio >= 0.979`, high LAB yellowness (`mean_b = 184–200 > mean_a = 140–149`), high `solidity` (`0.91–0.99`) and `circularity` (`0.67–0.87`).
- **Red apples**: `circular_mean_h` near `0/179` (`178.1–179.9` or `0.4–5.4`), `red_hue_ratio >= 0.90`, and LAB redness `mean_a = 155–185 > mean_b`.
- **Yellow/stem apple fragments in `orange_mask`**: Smaller areas (`767–3,666` px), lower `mean_b` (`153–175`), and lower `extent`/`solidity` (`0.14–0.53`), often nested inside apple bounding boxes.

### 3. Verification
- `python main.py --phase 7`: Extracted features for all **185** watershed candidates across 7/7 dataset images into `outputs/reports/phase7_features.csv`.
- `python -m pytest -v`: **23 passed in 8.71s** (`tests/test_phase1_image_io.py` through `tests/test_phase7_features.py`).

---

## Phase 8 — Rule-Based Apple vs. Orange Classification (Completed)

### 1. Implementation
- Added configurable classification thresholds in `src/config.py`: `CLASSIFY_MIN_MASK_PIXELS = 250`, `CLASSIFY_MIN_SATURATION = 85.0`, `CLASSIFY_MIN_SOLIDITY = 0.35`, `CLASSIFY_MIN_EXTENT = 0.20`, `CLASSIFY_MIN_CONFIDENCE = 0.70`, `CLASSIFY_MIN_MARGIN = 0.15`, hue/LAB boundaries (`CLASSIFY_ORANGE_MIN_SAT = 165.0`, `CLASSIFY_ORANGE_MIN_LAB_B = 175.0`, `CLASSIFY_APPLE_MIN_LAB_A = 148.0`), and optional `INCLUDE_GREEN_APPLE_RULE = False`.
- Created `src/classification.py` with `ClassificationResult`, `classify_candidate()`, `classify_candidates()`, and `export_classification_csv()`.
- Scoring combines colour dominance inside the region mask (wrap-around red hue + LAB `a*` vs. orange hue + saturation + LAB `b*`) with compact shape support (`circularity`, `solidity`). Low-saturation, irregular sliver, or low-confidence/low-margin candidates return `unknown` rather than forcing a class.
- Added `--phase 8` in `main.py` exporting `outputs/reports/phase8_classification.csv` and `outputs/reports/phase8_classification_summary.csv`.

### 2. Classification Results & Error Measurements
- **Mixed dataset (`input`, `validation`, `test`) before Phase 9 deduplication**:
  - `input/1.png`: `5` apple, `7` orange, `1` unknown (GT: `5` apple [incl. 3 green], `6` orange).
  - `input/2.png`: `10` apple, `9` orange, `8` unknown (GT: `8` apple, `8` orange — 8 pale yellow/stem apple patches rejected as `unknown`).
  - `input/5.png`: `3` apple, `2` orange, `4` unknown (GT: `5` apple [incl. 2 green], `2` orange — all 4 spurious yellow apple patches rejected as `unknown`).
  - `validation/3.png`: `21` apple, `18` orange, `2` unknown (GT: `10` apple, `13` orange — bi-color apples fragment across masks).
  - `validation/6.png`: `13` apple, `19` orange, `2` unknown (GT: `32` apple, `0` orange — yellow apples classified as `orange` by colour rule).
  - `test/4.png`: `15` apple, `9` orange, `4` unknown (GT: `14` visible apple, `5` visible orange).
  - `test/7.jpg`: `23` apple, `9` orange, `1` unknown (GT: `3` visible apple, `5` visible orange — warm basket/cloth false positives).
- **Supplementary Fruits-360 evaluation (50 isolated samples per variety)**:
  - `Apple Red 1`: `50/50` correct (`0` wrong, `0` unknown).
  - `Apple Red Delicious 1`: `50/50` correct (`0` wrong, `0` unknown).
  - `Orange 1`: `50/50` correct (`0` wrong, `0` unknown).
  - `Orange 2`: `50/50` correct (`0` wrong, `0` unknown).
  - `Apple Red Yellow 1` (bi-color): `5/50` correct, `45/50` misclassified as `orange` (yellow skin overlaps orange hue).
  - `Apple Golden 1` (yellow): `0/50` correct, `50/50` misclassified as `orange`.

### 3. Verification
- `python main.py --phase 8`: Classified all **185** candidates across 7/7 mixed dataset images.
- `python -m pytest -v`: **26 passed in 9.06s** (`tests/test_phase1_image_io.py` through `tests/test_phase8_classification.py`).

---

## Phase 9 — Complete Detection Pipeline (Completed)

### 1. Implementation
- Added reconciliation, filtering, and reporting config thresholds in `src/config.py` (`MIN_DETECTION_AREA_RATIO = 0.004`, `MAX_DETECTION_AREA_RATIO = 0.50`, `DUPLICATE_IOU_THRESHOLD = 0.35`, `DUPLICATE_CONTAINMENT_THRESHOLD = 0.65`, `FRAGMENT_CONTAINMENT_THRESHOLD = 0.45`, `FRAGMENT_IOU_THRESHOLD = 0.25`).
- Implemented end-to-end orchestration in `src/detection.py`:
  - `FruitDetection`, `ImageDetectionResult`, `_bbox_iou_and_containment()`, `_scale_bbox_to_original()`.
  - `reconcile_and_filter_detections()`: excludes `unknown` and out-of-range detections, prevents cross-mask double counting and same-class watershed over-splits, sorts top-to-bottom/left-to-right, assigns stable labels (`Apple 1`, `Orange 1`, ...), and maps boxes/areas back to original image pixels.
  - `detect_fruits_in_image()` and `run_detection_pipeline()` supporting both single-image and directory CLI execution.
- Added `draw_final_detections()` in `src/visualization.py` drawing class-colored bounding boxes, labels, confidence scores, and count banner on an unmodified copy of `original_bgr`.
- Updated `main.py` so `--phase 9` is the default (`python main.py --input <file_or_dir> --output outputs/annotated`), exporting `detections.csv`, `detections.json`, `detection_summary.csv`, `detection_summary.json`, and `detection_features.csv`.

### 2. End-to-End Pipeline Results (`dataset/`)
| Image | Split | Pred Apple | Pred Orange | Pred Unknown | Pred Total | GT (Apple / Orange / Total) | Time (ms) |
|---|---|---|---|---|---|---|---|
| `input/1.png` | `input` | 2 | 6 | 2 | 8 | 5 (2 red, 3 green) / 6 / 11 | 457.45 |
| `input/2.png` | `input` | 9 | 8 | 8 | 17 | 8 / 8 / 16 | 369.73 |
| `input/5.png` | `input` | 2 | 2 | 5 | 4 | 5 (3 red/bi-color, 2 green) / 2 / 7 | 241.55 |
| `validation/3.png` | `validation` | 6 | 16 | 15 | 22 | 10 / 13 / 23 | 328.38 |
| `validation/6.png` | `validation` | 9 | 10 | 10 | 19 | 32 / 0 / 32 | 196.69 |
| `test/4.png` | `test` | 5 | 4 | 11 | 9 | 14 / 5 / 19 (visible) | 377.27 |
| `test/7.jpg` | `test` | 1 | 4 | 22 | 5 | 3 / 5 / 8 (visible) | 1131.52 |

- **Strong baseline cases (`1.png`, `2.png`, `5.png`)**: `1.png` detects `2/2` red apples and `6/6` oranges with zero duplicate boxes; `2.png` detects `8/8` touching oranges and `9` apple boxes (`7/8` apples 1-to-1, 1 stem-pit split); `5.png` detects `2/2` red apples and `2/2` oranges while filtering all yellow fragments as `unknown`.
- **Failure cases (`3.png`, `6.png`, `4.png`, `7.jpg`)**: Bi-color/yellow apples (`3.png`, `6.png`) trigger `Orange` detections on yellow skin; green apples are excluded by the two-colour baseline (`1.png`, `5.png`, `6.png`, `4.png`, `7.jpg`); warm wooden crate (`4.png`) and sunlit wicker basket (`7.jpg`) merge warm background regions with fruits.

### 3. Verification
- `python main.py --input dataset --output outputs/annotated --recursive`: Annotated all **7/7** images (`84` total accepted detections) and wrote CSV/JSON reports.
- `python main.py --input dataset/input/1.png --output outputs/annotated/single_check --reports-dir outputs/reports/single_check`: Single-image mode succeeded (`2` apples, `6` oranges, `8` total in `435.69 ms`).
- `python -m pytest -v`: **31 passed in 8.75s** (`tests/test_phase1_image_io.py` through `tests/test_phase9_pipeline.py`).

---

## Phases 10–12 — Evaluation, Optional UI, and Final Documentation (Completed)

### 1. Implementation
- **Phase 10 (`src/evaluation.py`, `tests/test_phase10_evaluation.py`)**: Implemented `compute_count_accuracy_pct()`, `evaluate_mixed_dataset()`, and `evaluate_fruits360_varieties()`, wired `--phase 10` in `main.py`, and exported `outputs/reports/evaluation_results.csv`, `outputs/reports/evaluation_summary.json`, and `outputs/reports/fruits360_evaluation.csv`.
- **Phase 11 (`app.py`)**: Added an optional Streamlit UI supporting image upload, optional green-apple toggle, side-by-side original/annotated display, class/total metrics, and expandable intermediate masks (`python -m py_compile app.py` passed).
- **Phase 12 (`README.md`)**: Documented the full classical CV architecture, workflow diagram, installation/CLI instructions, exact observed evaluation tables, and honest limitations.

### 2. Evaluation Results (`python main.py --phase 10`)
- **Mixed dataset (two-colour baseline, 7 images)**: Apple MAE `6.43`, Orange MAE `2.14`, Total MAE `4.86`, Mean count accuracy `69.79%`, Mean time `378.19 ms/image`.
- **Mixed dataset (with `--include-green`)**: `1.png` `100.00%` (`5/5` apples, `6/6` oranges), `6.png` `87.50%`, overall Total MAE `3.29`, Mean count accuracy `78.24%`.
- **Fruits-360 isolated check (`50` per variety)**: `Apple Red 1`, `Apple Red Delicious 1`, `Apple Crimson Snow 1`, `Orange 1`, and `Orange 2` all achieved `50/50 (100.0%)`; `Apple Granny Smith 1` achieved `50/50 (100.0%)` with `--include-green`; `Apple Golden 1` (`0/50`) and `Apple Red Yellow 1` (`5/50`) quantify the yellow-hue limitation.

### 3. Final Verification
- `python main.py --phase 10`: Completed cleanly and exported evaluation CSV/JSON artifacts.
- `python -m pytest -v`: **34 passed in 9.11s** (`tests/test_phase1_image_io.py` through `tests/test_phase10_evaluation.py`).
