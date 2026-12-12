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
