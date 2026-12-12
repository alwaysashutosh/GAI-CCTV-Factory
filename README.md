# Guardex AI — Real-Time Conveyor Belt Monitoring System

A modular computer vision pipeline for fixed-camera conveyor belt footage that tracks mixed objects, counts directional line crossings, estimates individual object speeds using planar homography calibration, and measures conveyor belt motion independently of carried objects.

---

## Architecture

```text
Video Input (src/video_input.py)
    ↓  Frame-by-frame streaming with real timestamps
Preprocessing & Camera Monitor (src/preprocessing.py)
    ↓  Conveyor ROI polygon + background-feature stability check
YOLO Detection (src/detector.py)
    ↓  Ultralytics YOLO11n (pretrained baseline or custom fine-tuned weights)
ByteTrack Multi-Object Tracking (src/tracker.py)
    ↓  Kalman prediction + two-stage high/low confidence association
┌─────────────────────────┬─────────────────────────┬─────────────────────────┐
│ Object Counter          │ Individual Object Speed │ Independent Belt Speed  │
│ (src/object_counter.py) │ (src/object_speed.py)   │ (src/belt_speed.py)     │
│                         │ + src/calibration.py    │                         │
└─────────────────────────┴─────────────────────────┴─────────────────────────┘
    ↓
Visualization & Streamlit Dashboard (src/visualization.py, src/pipeline.py, app.py)
```

---

## Technology Stack

- **Python 3.11**, **OpenCV** (`4.8.1`), **NumPy**, **SciPy**, **Pandas**, **PyYAML**
- **Ultralytics YOLO11n** & **PyTorch**
- **ByteTrack** (custom two-stage Kalman + `linear_sum_assignment` implementation)
- **Streamlit** (interactive monitoring dashboard)
- **Pytest** (automated unit & integration tests)

---

## Installation

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\activate
pip install -r requirements.txt
python scripts/verify_env.py
```

---

## Usage

### 1. Run the End-to-End CLI Pipeline
```powershell
.\.venv\Scripts\python.exe src/pipeline.py `
  --video data/videos/input/VID_20261211_162938795.mp4 `
  --stride 2 `
  --out-video outputs/pipeline_annotated.mp4 `
  --out-csv outputs/pipeline_metrics.csv `
  --out-json outputs/pipeline_summary.json
```

### 2. Launch the Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Calibration Procedure (`m/s` vs `px/s`)

A monocular camera cannot determine physical metres-per-second without a real-world scale reference:
1. Inspect `config/calibration_default.yaml` (pre-populated with the four visible belt corners for `VID_20261211_162938795.mp4` at `808×1070`).
2. Measure the physical belt width (metres) and visible segment length (metres) on the real conveyor.
3. Update `world_points_m` and set `calibrated: true`.
4. While `calibrated: false`, all object and belt speeds are reported in **`px/s` and explicitly labeled `UNCALIBRATED`** — never fabricated as `m/s`.

---

## Dataset Preparation & Custom YOLO Fine-Tuning

Pretrained COCO `yolo11n.pt` misses workshop boxes, zippered cases, and backlit transparent jars (`58.8%` zero-detection frames on `VID_20261211_162938795.mp4`; see [pretrained_detection_report.md](docs/pretrained_detection_report.md)).

To fine-tune on human-verified annotations:
1. **Extract distinct frames** (already generated in `data/annotation_candidates/`):
   ```powershell
   .\.venv\Scripts\python.exe training/prepare_dataset.py --interval 15 --max-per-video 60
   ```
2. **Annotate** frames in [CVAT](https://www.cvat.ai/) or [Roboflow](https://roboflow.com/) using `config/dataset.yaml` classes (`jar`, `box`, `case`) or a unified `object` class, splitting strictly by recording session to avoid leakage.
3. **Validate** dataset & split isolation:
   ```powershell
   .\.venv\Scripts\python.exe training/validate_dataset.py --dataset data/dataset --data-yaml config/dataset.yaml
   ```
4. **Train, evaluate, and compare** against pretrained weights:
   ```powershell
   .\.venv\Scripts\python.exe training/train.py --weights models/yolo11n.pt --epochs 50
   .\.venv\Scripts\python.exe training/evaluate.py --weights outputs/training/guardex_yolo11n/weights/best.pt
   .\.venv\Scripts\python.exe training/compare_models.py --finetuned outputs/training/guardex_yolo11n/weights/best.pt
   ```

---

## Evaluation Summary & Known Limitations

- **Tests:** `15/15` automated tests passing (`pytest -v`).
- **Measured Baseline (`VID_20261211_162938795.mp4`, stride 2, CPU):** `5.33 FPS` (`187.74 ms/frame`), `total_count=2` (pretrained COCO under-counts non-COCO items), belt speed median `11.42 px/s` across `258` `RUNNING` frames (`342` `LOW_CONFIDENCE` frames on plain-surface intervals).
- **Known Limitations:**
  - **Plain belt surface:** Optical flow requires visible surface scuffs, edges, or the bolted belt splice; featureless intervals report `LOW_CONFIDENCE` rather than copying object speed.
  - **Camera stability:** `20261211_162638.mp4` and `20261211_162638 (1).mp4` are handheld with camera shake; `VID_20261211_162938795.mp4` is tripod-fixed.
  - **Perspective occlusion:** End-on oblique viewing causes foreground objects to partially occlude trailing items.

See [docs/video_analysis.md](docs/video_analysis.md), [docs/system_architecture.md](docs/system_architecture.md), and [docs/final_evaluation.md](docs/final_evaluation.md) for full details.
