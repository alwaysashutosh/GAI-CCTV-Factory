# Task 2 — Classical Computer Vision Fruit Detection
## Step-by-step development guide for Claude Code

## 1. Project objective

Build a fruit detection and classification system using **traditional computer vision only**.

The program must accept one image containing multiple apples and oranges, identify each individual fruit, classify it as an apple or orange, draw a bounding box and label around each detected fruit, and report class-wise and total counts.

Example input:
- 4–5 apples and 4–5 oranges in one image.
- Fruits may be separated, touching, or partially overlapping.

Example output:
- Apple 1, Apple 2, ...
- Orange 1, Orange 2, ...
- Apple count, orange count, total fruit count.
- An annotated image with a bounding box around each detected fruit.

### Strict constraints
- Use Python and OpenCV.
- Do not use YOLO, Detectron, TensorFlow, PyTorch, pretrained models, foundation models, or cloud vision APIs.
- Do not train a machine-learning object detector.
- Use classical image processing: colour spaces, thresholding, morphology, distance transform, watershed, contours, and hand-designed features/rules.
- Keep the implementation explainable. Document why each processing step is used.
- Do not claim perfect detection. Record failures and limitations honestly.

This project is not a conveyor-belt project. It is a separate still-image fruit detection task.

---

## 2. Recommended scope and dataset

### Fruit classes
Start with exactly two classes:
1. `apple`
2. `orange`

For the first working version, use mostly red apples and orange-coloured oranges against a plain, light, non-reflective background. Green apples can be added as a later test case; they complicate colour-only classification.

### Images to collect
Start with 10–20 real photographs. A practical initial set is:
- 3–4 images with fruits separated.
- 3–4 images with fruits touching.
- 2–3 images with partial overlap.
- 2–3 images with random arrangements.
- 2–3 images with different lighting or backgrounds.

Aim for approximately 8–10 fruits per image, but vary the count and positions. Take photographs using a phone if possible. Use a top-down camera angle, focus clearly, and avoid harsh shadows. Keep some images aside as unseen final test images.

### Dataset organisation
Use this structure:

```text
task-2-fruit-detection/
├── dataset/
│   ├── input/
│   ├── validation/
│   └── test/
├── outputs/
│   ├── masks/
│   ├── intermediate/
│   ├── annotated/
│   └── reports/
├── src/
│   ├── config.py
│   ├── image_io.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── watershed.py
│   ├── features.py
│   ├── classification.py
│   ├── detection.py
│   ├── visualization.py
│   └── evaluation.py
├── tests/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

Do not use the same photograph in both development and final testing. If multiple photographs are near-identical views of the same arrangement, keep them in the same split.

### Optional public data
A public multi-fruit dataset such as Fruits-360 can be used for supplementary experiments, but first confirm its licence and whether its images match the task. Many Fruits-360 images show isolated fruits and are not a substitute for photographs containing several touching fruits. The main evaluation should use the actual task-style images.

---

## 3. Environment setup

Use Python 3.10 or newer.

Recommended packages:

```bash
pip install opencv-python numpy matplotlib pandas pytest
```

Create `requirements.txt` with the packages actually used and tested. Avoid adding large deep-learning frameworks because they are outside the task constraints.

Verify the environment:

```bash
python --version
python -c "import cv2, numpy, matplotlib, pandas; print('OpenCV:', cv2.__version__)"
```

---

## 4. Development phases

Implement one phase at a time. After each phase:
1. Run it on at least one real input image.
2. Save useful intermediate images.
3. Inspect the results visually.
4. Add or update tests where appropriate.
5. Summarise what works, what fails, and what should happen next.

Do not build the entire pipeline in one large step without checking intermediate outputs.

### Phase 1 — Inspect and understand the images

Tasks:
- Load all input images using OpenCV.
- Check image dimensions, channel count, file readability, and image type.
- Display a sample of images with Matplotlib.
- Inspect lighting, shadows, background colours, fruit colours, touching regions, and overlap.
- Record the expected number of apples and oranges for each image in a simple CSV file, for example `dataset/ground_truth.csv`.

Save a small dataset summary to `outputs/reports/dataset_summary.csv`.

Acceptance criteria:
- Every input image can be opened.
- The image dimensions and expected fruit counts are recorded.
- There is a clear description of the conditions that may make segmentation difficult.

### Phase 2 — Image preprocessing

Implement in `src/preprocessing.py`.

Tasks:
- Read a BGR image.
- Validate that it is not empty.
- Optionally resize very large images while preserving aspect ratio.
- Apply a modest Gaussian blur to reduce sensor noise.
- Convert the image to HSV and optionally LAB.
- Save the original, blurred, HSV visualisation, and LAB visualisation.

Important:
- Do not blur so strongly that fruit boundaries disappear.
- Do not assume one colour threshold works for every lighting condition.
- Keep the original image unchanged for final annotation.

Acceptance criteria:
- Preprocessing works on all dataset images.
- Intermediate images are saved and can be inspected.
- The output dimensions are known and consistent.

### Phase 3 — Create fruit colour masks

Implement in `src/segmentation.py`.

Initial approach:
- Use HSV thresholding to identify likely red apple pixels and orange fruit pixels.
- Red often wraps around the hue boundary in OpenCV HSV, so use two red hue ranges and combine them.
- Use a separate hue/saturation/value range for orange.
- Make thresholds configurable in `src/config.py`, rather than hardcoding them throughout the code.
- Consider LAB colour information as an additional cue if HSV alone is unstable.
- Exclude very low-saturation background pixels where appropriate.

Important limitations:
- Colour is a clue, not proof of fruit identity.
- A brown/red background or warm lighting can cause false positives.
- Red apples may contain yellow or green patches; orange skins vary in shade.
- Green apples are not included in the initial two-colour rule. Add them only after the red-apple/orange baseline works.

Save:
- `outputs/masks/apple_mask_*.png`
- `outputs/masks/orange_mask_*.png`
- `outputs/masks/combined_mask_*.png`

Acceptance criteria:
- Most fruit pixels are included in the correct masks on simple images.
- Background false positives are visible and documented.
- Thresholds can be tuned without editing the algorithm code.

### Phase 4 — Clean masks with morphology

Tasks:
- Apply morphological opening to remove small isolated noise.
- Apply morphological closing to fill small holes and join fragmented pixels belonging to one fruit.
- Choose kernel size relative to image resolution and document it.
- Use separate masks for the two classes initially.
- Avoid excessive closing, which can merge two touching fruits into one large region.

Save before-and-after masks for comparison.

Acceptance criteria:
- Small noise is reduced.
- Fruit regions are more continuous.
- Adjacent fruits are not unintentionally merged more than necessary.

### Phase 5 — Detect connected components and contours

Tasks:
- Find external contours from the cleaned masks.
- Calculate contour area, perimeter, bounding rectangle, centroid, and contour circularity.
- Filter obvious tiny noise regions using configurable area limits.
- Save a debug image showing every candidate contour and its bounding box.
- Keep candidate-region data in a structured form.

Use contour area and shape as filtering features, not as an unquestionable fruit detector. A partially hidden fruit may have an irregular contour.

Acceptance criteria:
- Separated fruits generally produce one candidate each.
- Tiny noise is filtered.
- Candidate measurements are saved or logged for debugging.

### Phase 6 — Separate touching fruits using distance transform and watershed

This is a central part of the project.

Tasks:
1. Start from the cleaned binary mask.
2. Compute the distance transform.
3. Identify reliable local maxima as likely fruit centres.
4. Use a configurable threshold to create sure foreground markers.
5. Estimate sure background by dilation.
6. Create unknown boundary regions.
7. Label connected foreground markers.
8. Run OpenCV watershed on a suitable three-channel image.
9. Convert watershed regions into individual candidate fruit regions.
10. Visualise markers, boundaries, and final regions in separate debug images.

Important:
- Watershed depends on good markers. Poor markers can split one fruit into several regions or leave touching fruits merged.
- Tune distance-transform threshold and morphology kernel using real examples.
- Do not count watershed boundary pixels as a fruit.
- Avoid treating every tiny watershed region as a fruit; apply area and shape checks.
- Test each class mask separately first, then evaluate whether a combined mask is useful.
- For substantial overlap, the visible pixels may not reveal the true boundary. Report this as a limitation rather than inventing an exact separation.

Acceptance criteria:
- Separated fruits remain single regions.
- Common touching-fruit cases are separated more successfully than the contour-only baseline.
- The program saves a watershed debug image for every test image.

### Phase 7 — Extract features for each candidate

Implement in `src/features.py`.

For each candidate region, calculate features such as:
- Area and perimeter.
- Bounding-box width, height, and aspect ratio.
- Circularity: `4 * pi * area / perimeter^2`.
- Solidity: contour area divided by convex-hull area.
- Extent: contour area divided by bounding-box area.
- Mean and median HSV values inside the region.
- Optional LAB colour statistics.

Use a region mask so that background pixels inside a rectangular bounding box do not dominate the colour statistics.

Handle division-by-zero and empty regions safely.

Acceptance criteria:
- Feature extraction returns valid numeric values for each candidate.
- Features can be exported to CSV for inspection.
- No feature is assumed to be a universal rule for all fruit.

### Phase 8 — Classify apple versus orange

Implement a transparent rule-based baseline in `src/classification.py`.

Suggested initial logic:
- Use the candidate's mean/median hue and saturation to distinguish red-dominant from orange-dominant regions.
- Account for red hue wrapping in HSV.
- Use colour statistics from the segmented fruit pixels, not the whole bounding rectangle.
- Use shape features as supporting evidence only. Apples and oranges can both be approximately round.
- If the colour/shape evidence is ambiguous, return `unknown` or `low_confidence` instead of forcing a class.
- Keep thresholds configurable and explain each threshold.

Do not claim that a simple colour rule can reliably identify every apple and orange under arbitrary lighting. Test the rule on the held-out images.

Optional later improvement:
- Add a small, explicitly documented hand-designed scoring rule combining colour and shape features.
- Do not silently introduce a trained classifier or pretrained model.

Acceptance criteria:
- Each accepted fruit candidate receives `apple`, `orange`, or `unknown`.
- The decision and confidence/score are available for debugging.
- Classification errors are measured on validation/test images.

### Phase 9 — Build the complete detection pipeline

Implement orchestration in `src/detection.py` and `main.py`.

For each input image:
1. Load and validate the image.
2. Preprocess it.
3. Create apple and orange masks.
4. Clean masks.
5. Find candidate regions.
6. Apply watershed where needed.
7. Extract features.
8. Classify candidates.
9. Filter duplicate or invalid detections.
10. Assign stable labels within the image, such as Apple 1, Apple 2, Orange 1.
11. Draw bounding boxes and labels.
12. Calculate class-wise and total counts.
13. Save the annotated image and a machine-readable detection report.

Important:
- If the same fruit is detected in both class masks, prevent double counting. Use overlap/IoU checks or a combined candidate reconciliation step.
- Do not count a candidate twice because of multiple contours or watershed fragments.
- Make the counting rules explicit.
- Count only accepted detections in the class totals; report unknown candidates separately.

Suggested command:

```bash
python main.py --input dataset/input/fruits_01.jpg
```

Support processing a whole directory:

```bash
python main.py --input dataset/test --output outputs/annotated
```

Expected outputs:
- Annotated image (`.jpg` or `.png`).
- Optional individual class masks.
- Candidate feature CSV.
- Detection summary CSV or JSON.

Example report fields:
`image_name, detection_id, predicted_class, confidence_or_score, x, y, width, height, area`

### Phase 10 — Evaluation and testing

Create `src/evaluation.py` and tests under `tests/`.

For each test image, record:
- Ground-truth apple count.
- Ground-truth orange count.
- Predicted apple count.
- Predicted orange count.
- Predicted unknown count.
- Correct detections, missed fruits, and false positives where manually verifiable.
- Processing time.

Useful metrics:
- Count accuracy per image: compare predicted class counts with manually recorded counts.
- Precision and recall for fruit detections, if you have manually labelled bounding boxes.
- Classification accuracy for correctly matched fruit detections.
- Mean processing time per image.

Do not report only an overall percentage without explaining how it was calculated. If you do not have manually labelled bounding boxes, do not claim object-detection mAP. Count accuracy alone is not the same as detection precision/recall.

Write tests for:
- Invalid or unreadable image paths.
- Empty image input.
- Correct mask dimensions.
- No detections on a plain background image.
- One isolated apple and one isolated orange.
- Multiple separated fruits.
- Touching fruits.
- Duplicate detection prevention.
- Correct count aggregation.
- Output image and report creation.

Create a results table in the README with per-image ground truth and predicted counts. Include failure cases.

### Phase 11 — Optional simple interface

Only after the command-line pipeline works, optionally build a small Streamlit interface.

Possible features:
- Upload one image.
- Show original and annotated images side by side.
- Show apple, orange, unknown, and total counts.
- Optionally show intermediate masks for debugging.

The interface is optional. Do not let it delay the core algorithm or evaluation.

### Phase 12 — Documentation and final submission

The README should include:
1. Problem statement.
2. Project objective.
3. Explicit statement that the solution uses classical computer vision and no pretrained detector.
4. System workflow.
5. Algorithms and why they were selected.
6. Installation instructions.
7. How to run on one image and a directory.
8. Example input and output images.
9. Evaluation method and results.
10. Known limitations and future improvements.

Include a small set of original input images and corresponding outputs, subject to file-size and dataset licensing constraints.

---

## 5. Implementation rules for Claude Code

Follow these rules throughout development:

1. First inspect the existing repository and available images. Do not overwrite user files.
2. Before coding, report the current folder structure and identify the available input images.
3. Implement only the current phase, then run it and show the result.
4. Do not move to the next phase until the current phase's acceptance criteria are met or its limitations are documented.
5. Use modular, readable Python functions with type hints where useful.
6. Keep thresholds and kernel sizes in a configuration file.
7. Add comments explaining non-obvious image-processing decisions.
8. Handle missing files, unsupported formats, empty images, and unexpected image dimensions gracefully.
9. Save intermediate masks and debug images so that the pipeline is explainable.
10. Do not invent test results, dataset counts, or accuracy numbers.
11. Do not use pretrained models or deep-learning libraries.
12. Do not claim that generated illustrative images are real test results. Run the code on the supplied photographs.
13. Keep a short development log in the README or `DEVELOPMENT_LOG.md`, recording each completed phase and its test outcome.
14. If a technique fails, inspect and explain the failure before adding complexity.

## 6. Recommended order of work

| Order | Deliverable | Must work before moving on |
|---|---|---|
| 1 | Dataset inspection | Images load and ground truth is recorded |
| 2 | Preprocessing | Intermediate colour-space images are saved |
| 3 | Colour masks | Apples/oranges are broadly isolated |
| 4 | Morphology | Masks are cleaner without excessive merging |
| 5 | Contours | Candidate regions and boxes are visible |
| 6 | Watershed | Touching fruit separation is tested |
| 7 | Features and classification | Each candidate has features and a class/unknown label |
| 8 | Full pipeline | Annotated image and counts are produced |
| 9 | Evaluation | Results and failure cases are documented |
| 10 | Optional UI and final README | Reproducible submission is ready |

## 7. Definition of done

The project is ready for submission when:
- It runs locally from documented instructions.
- It processes real images containing multiple apples and oranges.
- It produces an individual bounding box and label for each accepted detection.
- It separates at least some touching-fruit cases using watershed.
- It reports apple, orange, unknown, and total counts.
- It saves annotated images and structured detection results.
- It has been tested on images not used for threshold tuning.
- It reports actual results and known failure cases honestly.
- It uses no YOLO, pretrained detector, neural network, or cloud vision API.

## 8. Important technical limitations to understand

- Colour segmentation works best when fruit colours differ from the background.
- Red apples can have yellow, green, or dark regions; oranges can vary in hue.
- White backgrounds can be easy for segmentation but highlights and shadows may fragment masks.
- Touching objects can merge into one connected component. Watershed can help if distinct fruit-centre markers are found.
- Heavy overlap or occlusion may make exact individual boundaries impossible from one image.
- Shape alone cannot reliably distinguish apples from oranges.
- A rule-based colour classifier is a controlled baseline, not a general-purpose fruit recognition system.

**Recommended first milestone:** Get a photograph with 4–5 red apples and 4–5 oranges, all separated on a plain light background. Make the program create clean masks and one contour/bounding box per fruit. Only then move to touching and overlapping fruits.
