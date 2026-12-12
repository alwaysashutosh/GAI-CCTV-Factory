# Classical Computer Vision Fruit Detection (Apples & Oranges)

## 1. Problem Statement
Detect, localize, classify, and count individual apples and oranges in still photographs containing multiple fruits that may be separated, touching, or partially overlapping—without using deep learning, pretrained detectors, or external vision APIs.

## 2. Project Objective
Given an input image containing multiple apples and oranges:
1. Segment likely fruit regions using classical colour-space and morphological processing.
2. Separate touching fruits using distance transform and OpenCV watershed.
3. Extract geometric and masked HSV/LAB colour features for each candidate region.
4. Classify each region transparently as `apple`, `orange`, or `unknown`.
5. Deduplicate overlapping detections across masks, draw bounding boxes with stable labels (`Apple 1`, `Apple 2`, `Orange 1`, ...), and report class-wise and total counts alongside machine-readable CSV/JSON reports.

## 3. Classical Computer Vision Constraint
This implementation uses **traditional computer vision only** (`Python 3.11` and `OpenCV 4.8.1`). It does **not** use YOLO, Detectron, TensorFlow, PyTorch, pretrained models, neural networks, foundation models, or cloud vision APIs.

## 4. System Workflow

```mermaid
flowchart LR
    A["Load & Validate BGR Image"] --> B["Aspect-Preserving Resize & 5x5 Gaussian Blur"]
    B --> C["HSV + Optional LAB Colour Masks"]
    C --> D["Resolution-Scaled Elliptical Morphology"]
    D --> E["Distance Transform + Peak NMS + Foreground-Masked Watershed"]
    E --> F["Masked HSV/LAB & Shape Feature Extraction"]
    F --> G["Rule-Based Classifier (apple / orange / unknown)"]
    G --> H["IoU & Containment Reconciliation"]
    H --> I["Annotated Image + CSV/JSON Reports"]
```

## 5. Algorithms and Design Rationale
1. **Preprocessing (`src/preprocessing.py`)**:
   - Aspect-ratio-preserving downscaling (`MAX_IMAGE_SIDE = 1280`, `cv2.INTER_AREA`) keeps high-resolution phone photos (`7.jpg` at `2592x3456` → `960x1280`) consistent for fixed-ratio morphology kernels while leaving the original BGR untouched for final annotation.
   - Modest `(5, 5)` Gaussian blur suppresses citrus peel pores and sensor noise without erasing fruit edges.
   - Converts blurred BGR to HSV (hue separation + saturation gating) and CIELAB (`a*` green–red and `b*` blue–yellow axes).
2. **Colour Segmentation (`src/segmentation.py`)**:
   - Uses two wrap-around OpenCV HSV red ranges (`[0..8]` and `[168..179]`) for red apples and `[9..26]` for oranges, gated by `S >= 75/85` (rejects white/gray backgrounds) and `V >= 45/50` (rejects dark/black wood backgrounds).
   - Optional green-apple rule (`--include-green`) and LAB refinement are configurable in `src/config.py`.
3. **Morphological Cleaning (`src/segmentation.py`)**:
   - Applies elliptical `MORPH_OPEN` (`0.7%` of `min(H, W)`, clamped odd `[3, 9]`) to remove isolated specks, followed by modest elliptical `MORPH_CLOSE` (`1.2%`, clamped odd `[5, 13]`) to fill small pores without aggressively merging adjacent fruits.
4. **Touching-Fruit Separation (`src/watershed.py`)**:
   - Computes Euclidean distance transform (`cv2.DIST_L2`) after filling only tiny pinholes (`< 0.08%` of image area) so inter-fruit gaps remain open.
   - Identifies per-component local maxima filtered by geometric radius separation (`0.82 * (r_i + r_j)`) and draws adaptive seed markers (`5–18 px`) that span stem pits.
   - Masks background pixels to `(0, 0, 0)` prior to `cv2.watershed` so background (`label = 1`) cannot flood inward across specular highlights; boundary pixels (`-1`) are excluded.
5. **Feature Extraction (`src/features.py`)**:
   - Computes circularity, solidity, extent, aspect ratio, and masked HSV/LAB statistics (`circular_mean_h` handles red hue wrap-around at `0/179`).
6. **Rule-Based Classification (`src/classification.py`)**:
   - Combines hue ratios, circular mean hue, saturation, LAB `a*`/`b*`, and shape support. Low-saturation (`mean_s < 85`), sliver (`solidity < 0.35` or `extent < 0.20`), or low-confidence/low-margin candidates are labeled `unknown` rather than forced.
7. **Reconciliation & Counting (`src/detection.py`)**:
   - Prevents cross-mask double counting (`IoU >= 0.35` or `containment >= 0.65`) and same-class watershed over-splits, excludes `unknown` candidates from class totals, and maps bounding boxes back to original image coordinates.

## 6. Installation
Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

For the optional Streamlit UI (`app.py`):

```bash
pip install streamlit
```

Verify environment:

```bash
python --version
python -c "import cv2, numpy, matplotlib, pandas; print('OpenCV:', cv2.__version__)"
```

## 7. How to Run

### Single image
```bash
python main.py --input dataset/input/1.png --output outputs/annotated
```

### Directory of images
```bash
python main.py --input dataset/test --output outputs/annotated
```

### All dataset splits (with optional green-apple extension or mask export)
```bash
python main.py --input dataset --output outputs/annotated --recursive
python main.py --input dataset --output outputs/annotated --recursive --include-green --save-masks
```

### Step-by-step phase inspection & evaluation
```bash
python main.py --phase 1 --input dataset --recursive   # Dataset inspection
python main.py --phase 2                               # Preprocessing visualizations
python main.py --phase 3                               # Raw colour masks
python main.py --phase 4                               # Morphology before/after
python main.py --phase 5                               # Contour candidates
python main.py --phase 6                               # Watershed debug images
python main.py --phase 7                               # Candidate features CSV
python main.py --phase 8                               # Candidate classification CSV
python main.py --phase 10                              # Quantitative count & Fruits-360 evaluation
```

### Unit & integration tests
```bash
python -m pytest -v
```

### Optional Streamlit interface
```bash
streamlit run app.py
```

## 8. Example Inputs and Outputs
- `dataset/input/1.png` → `outputs/annotated/input_1_detected.png` (two-colour baseline detects `2/2` red apples and `6/6` oranges; with `--include-green` detects `5/5` apples and `6/6` oranges).
- `dataset/input/2.png` → `outputs/annotated/input_2_detected.png` (4x4 touching grid: detects `8/8` oranges and `9` apple boxes with 1 stem-pit split).
- `dataset/input/5.png` → `outputs/annotated/input_5_detected.png` (dark wood background: detects `2/2` red apples and `2/2` oranges while filtering all yellow patches as `unknown`).
- Machine-readable outputs are written to `outputs/reports/detections.csv`, `outputs/reports/detections.json`, `outputs/reports/detection_summary.csv`, `outputs/reports/detection_summary.json`, and `outputs/reports/detection_features.csv`.

## 9. Evaluation Method and Results

**Evaluation scope**: Evaluation compares predicted class counts against manually recorded image-level counts in `dataset/ground_truth.csv`. Because manually annotated bounding boxes are not present, object-detection mAP is not claimed. Per-image count accuracy is computed explicitly as `max(0, 1 - |pred_total - gt_total| / gt_total) * 100`.

### Two-Colour Baseline (`python main.py --phase 10`)
| Image | Split | GT (Apple / Orange / Total) | Pred (Apple / Orange / Unknown / Total) | Total Count Accuracy | Time (ms) | Notes |
|---|---|---|---|---|---|---|
| `1.png` | `input` | 5 / 6 / 11 | 2 / 6 / 2 / 8 | 72.73% | 437.55 | 2/2 red apples & 6/6 oranges; 3 green apples excluded by baseline |
| `2.png` | `input` | 8 / 8 / 16 | 9 / 8 / 8 / 17 | 93.75% | 280.36 | 8/8 touching oranges; 7/8 apples 1-to-1 + 1 stem-pit split |
| `5.png` | `input` | 5 / 2 / 7 | 2 / 2 / 5 / 4 | 57.14% | 159.14 | 2/2 red apples & 2/2 oranges; 2 green apples excluded; 1 edge sliver |
| `3.png` | `validation` | 10 / 13 / 23 | 6 / 16 / 15 / 22 | 95.65% | 317.59 | Bi-color apple yellow skin triggers extra `orange` detections |
| `6.png` | `validation` | 32 / 0 / 32 | 9 / 10 / 10 / 19 | 59.38% | 192.06 | Yellow apples classified as `orange`; green apples excluded |
| `4.png` | `test` | 14 / 5 / 19 | 5 / 4 / 11 / 9 | 47.37% | 306.80 | Warm wooden crate merges background & fruits; heavy 3D occlusion |
| `7.jpg` | `test` | 3 / 5 / 8 | 1 / 4 / 22 / 5 | 62.50% | 953.80 | Warm wicker basket, cloth, and harsh sunlight shadows/glare |

- **Overall (7 images)**: Apple MAE `6.43`, Orange MAE `2.14`, Total MAE `4.86`, Mean total count accuracy `69.79%`, Mean processing time `378.19 ms/image`.
- **By split**:
  - `input` (3 images): Apple MAE `2.33`, Orange MAE `0.00`, Total MAE `2.33`, Mean count accuracy `74.54%`.
  - `validation` (2 images): Apple MAE `13.50`, Orange MAE `6.50`, Total MAE `7.00`, Mean count accuracy `77.52%`.
  - `test` (2 images): Apple MAE `5.50`, Orange MAE `1.00`, Total MAE `6.50`, Mean count accuracy `54.94%`.
- **With `--include-green` extension**: `1.png` reaches `5/5` apples, `6/6` oranges (`100.00%` count accuracy), `6.png` improves to `18` apples (`87.50%`), and overall total MAE improves to `3.29` (`78.24%` mean count accuracy), though `4.png` drops slightly (`36.84%`) due to adjacent red/green apple merging.

### Supplementary Fruits-360 Single-Fruit Classification Check (`50` images per variety)
Downloaded separately from `fruits-360/fruits-360-100x100` (`CC BY-SA 4.0`, `Images-Input/FRUITS_360_LICENSE.txt`) into `Images-Input/apple/` (`30` varieties, `16,571` images) and `Images-Input/orange/` (`6` varieties, `4,035` images):
- `Apple Red 1`: **50/50 (100.0%)**
- `Apple Red Delicious 1`: **50/50 (100.0%)**
- `Apple Crimson Snow 1`: **50/50 (100.0%)**
- `Orange 1`: **50/50 (100.0%)**
- `Orange 2`: **50/50 (100.0%)**
- `Apple Granny Smith 1`: `0/50` (`50 unknown`) in two-colour baseline; **50/50 (100.0%)** with `--include-green`
- `Apple Red Yellow 1`: `5/50 (10.0%)`, `45` misclassified as `orange`
- `Apple Golden 1`: `0/50 (0.0%)`, `50` misclassified as `orange`

## 10. Known Limitations and Future Improvements
1. **Yellow & bi-color apple ambiguity**: Yellow apple varieties (`Apple Golden`, `Apple Red Yellow`, `3.png`, `6.png`) fall inside orange HSV hues (`9..26`), causing false `orange` predictions. Future classical improvements: local Gabor/GLCM peel-pore texture features (oranges have dimpled citrus peel; apples have smoother skin).
2. **Warm & cluttered backgrounds**: Wooden crates (`4.png`) and wicker baskets (`7.jpg`) share orange/brown HSV ranges with fruit skins. Future improvements: background subtraction or edge/Hough circle voting inside candidate masks.
3. **3D occlusion & harsh lighting**: Heavily occluded fruits (`4.png`) and strong sunlight shadows/highlights (`7.jpg`) shift apparent hue and split regions.
4. **AVIF container files**: `Images-Input/mixed/6.png` retains AVIF container bytes (`ftypavif`) from its original `.avif` file and cannot be decoded directly by `cv2.imread`; `dataset/validation/6.png` contains a PNG-decoded copy while keeping the original user file untouched.
