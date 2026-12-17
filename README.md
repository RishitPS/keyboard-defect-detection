# Keyboard Defect Detection — Visual Quality Inspection Prototype

An affordable, modular AI-powered visual quality inspection prototype for keyboard manufacturing (designed with Indian MSME manufacturing lines in mind). The initial prototype focuses on **missing keycap detection (`missing-key`)** using **YOLOv8n**, OpenCV image-quality pre-checks, a dark industrial **Streamlit** dashboard, and an optional local **OpenCV webcam** inspector.

---

## 1. Problem Statement

Manual visual inspection of assembled keyboards on production lines is slow, fatiguing, and prone to human error—especially for missed keycaps or subtle assembly defects. Commercial machine-vision inspection rigs are often cost-prohibitive for small and medium manufacturing units in India. This project demonstrates a lightweight, low-cost camera + Python + YOLOv8 inspection pipeline that:

1. Inspects keyboard photographs (or live webcam frames) and highlights missing keycaps with bounding boxes and confidence scores.
2. Classifies each unit into **PASS**, **FAIL**, or **REVIEW** (flagging blurry, poorly lit, low-resolution, or borderline-confidence frames).
3. Exports annotated inspection images and structured JSON/CSV reports for traceability.

---

## 2. System Architecture & Future Extensibility

The inspection engine in [`src/predict.py`](src/predict.py) implements a pluggable `BaseInspectionModule` and `InspectionPipeline` architecture so new defect detectors can be added without rewriting the UI or reporting layer:

| Module | Target Defect Categories | Status |
|---|---|---|
| **YOLOv8n Object Detector** (`KeyboardDefectDetector`) | `missing-key` | **Active (Prototype v0.1)** |
| **Multi-Class Defect YOLO** | `damaged-keycap`, `scratch-crack`, `surface-discoloration` | Planned |
| **OCR & Layout Verification** | `misplaced-keycap`, `incorrect-character`, `rotated-keycap` | Planned |
| **Unsupervised Anomaly Detection** (PatchCore / EfficientAD) | `unknown-anomaly` | Planned |
| **OpenCV Geometric & Alignment Inspection** | Keycap spacing, row skew, frame alignment | Planned |
| **USB HID Functional Test** | Electrical switch actuation & matrix verification | Planned (separate station) |

---

## 3. Dataset Information & Inspection Findings

- **Source:** Roboflow Universe — [`converter-8byzv/keyboard-anomaly`](https://universe.roboflow.com/converter-8byzv/keyboard-anomaly)
- **License:** **CC BY 4.0** (attribution preserved in `data/raw/keyboard-anomaly/` and `data/processed/keyboard-missing-key/`)
- **Raw dataset (`data/raw/keyboard-anomaly/`, preserved unmodified):**
  - **614 total images** (`561` train, `53` valid; `640x640`), **624 valid bounding boxes**, **240 unique source image prefixes** (`3x` augmentations per source in `train`, `1x` in `valid`).
  - **0** corrupt images, **0** missing labels, **0** empty (defect-free) label files, **0** invalid bounding boxes.
  - **Corrupted `data.yaml` class names:** `nc: 26` (`0..25`) had lines from `README.roboflow.txt` exported as class names. Visual contact-sheet verification (`outputs/reports/class_previews/all_classes_overview.png`) confirmed all 26 class IDs annotate **missing keycaps** (exposed mechanical switches).
- **Cleaned dataset (`data/processed/keyboard-missing-key/`):**
  - All valid boxes are remapped to single class `0: missing-key`.
  - Pooled and deterministically split by **source image prefix** (`seed=42`, verified **0 cross-split prefix overlap**):
    - `train`: **434 images** (437 boxes, 168 source prefixes)
    - `valid`: **98 images** (98 boxes, 36 source prefixes)
    - `test`: **82 images** (89 boxes, 36 source prefixes — independent holdout of unseen source keyboards)
  - 6 test images copied to `data/samples/` for quick dashboard testing.

Full inspection output is saved in [`outputs/reports/dataset_inspection_report.md`](outputs/reports/dataset_inspection_report.md).

---

## 4. Repository Structure

```text
keyboard-defect-detection/
├── .streamlit/
│   └── config.toml                # Dark industrial UI theme
├── data/
│   ├── raw/keyboard-anomaly/      # Immutable original Roboflow dataset
│   ├── processed/keyboard-missing-key/  # Cleaned single-class 70/15/15 split
│   └── samples/                   # Sample holdout images for quick UI testing
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   └── training_colab.ipynb       # Self-contained Google Colab GPU training notebook
├── src/
│   ├── __init__.py
│   ├── utils.py                   # Config, logging, hardware detection, YOLO label parsing
│   ├── preprocess.py              # Image loading & blur/brightness/resolution checks
│   ├── inspect_dataset.py         # Raw dataset audit, dHash duplicate check & class previews
│   ├── clean_dataset.py           # Validation, single-class remap & leakage-free splitting
│   ├── train.py                   # Reproducible YOLOv8n training pipeline
│   ├── evaluate.py                # Val/test metrics, threshold sweep & latency benchmark
│   ├── predict.py                 # Modular inspection pipeline & PASS/FAIL/REVIEW logic
│   └── camera.py                  # Optional local OpenCV live webcam inspection
├── models/                        # Place trained best.pt here
├── outputs/
│   ├── predictions/
│   ├── reports/
│   └── metrics/
├── tests/
│   ├── test_dataset_pipeline.py
│   └── test_inference.py
├── app.py                         # Streamlit inspection dashboard
├── config.yaml                    # Portable hyperparameters, paths & thresholds
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. Installation & Environment Setup

### Standard setup (already configured in `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Enabling Local NVIDIA GPU Acceleration (RTX 3050 / CUDA)

If your virtual environment currently has CPU-only PyTorch (`+cpu`), upgrade `torch` and `torchvision` to the CUDA 12.6 wheel before running local training:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

---

## 6. Usage Commands

### 1. Inspect Raw Dataset
```powershell
.\.venv\Scripts\python.exe -m src.inspect_dataset
```
Outputs `outputs/reports/dataset_inspection_report.md`, `.json`, and `outputs/reports/class_previews/`.

### 2. Clean Dataset & Build Leakage-Free Splits
```powershell
.\.venv\Scripts\python.exe -m src.clean_dataset
```
Creates `data/processed/keyboard-missing-key/` with `train/`, `valid/`, `test/`, and `outputs/reports/cleaning_report.json`.

### 3. Train Model

**Option A — Google Colab (recommended if local GPU CUDA PyTorch is not installed):**
1. Open [`notebooks/training_colab.ipynb`](notebooks/training_colab.ipynb) in Google Colab and select a **T4 GPU** runtime.
2. Run all cells and upload `keyboard-anomaly.v1i.yolov8.zip` when prompted.
3. Download `best.pt` from the final cell and place it at `models/best.pt`.

**Option B — Local Training (after installing CUDA PyTorch for RTX 3050):**
```powershell
.\.venv\Scripts\python.exe -m src.train
```
Hyperparameters (from `config.yaml`): `yolov8n.pt`, `epochs=50`, `imgsz=640`, `batch=16` (auto-adjusts to `8` on <=4.5 GB VRAM or OOM), `patience=15`, `seed=42`.

### 4. Evaluate Trained Model
```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```
Generates `outputs/metrics/evaluation_report.json`, `.md`, confusion matrix plots, and confidence-threshold sweep (`0.15`, `0.25`, `0.35`, `0.50`).

### 5. CLI Image Prediction
```powershell
.\.venv\Scripts\python.exe -m src.predict --image data\samples\<sample_image>.jpg --conf 0.25 --save
```

### 6. Launch Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 7. Optional Local OpenCV Webcam Inspection
```powershell
.\.venv\Scripts\python.exe -m src.camera --list
.\.venv\Scripts\python.exe -m src.camera --camera 0 --conf 0.25
```
Controls: press `S` to save annotated frame + JSON report to `outputs/predictions/`, `Q` or `ESC` to quit.

### 8. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 7. V1 Baseline vs. V2 Hybrid Training & Evaluation Results

### V1 Baseline (`models/best_v1.pt`)
- **Training run:** **YOLOv8n** trained for **50 epochs** (`imgsz=640`, `batch=16`, `patience=15`, `seed=42`) on a Google Colab **Tesla T4 GPU** (`notebooks/training_colab.ipynb`), archived in `outputs/metrics/colab_v1/`.
- **Limitation observed:** Scored `1.0000` precision / `0.9213` recall on the V1 white-keyboard holdout test split, but failed (`0` detections above threshold) on an unseen black RGB mechanical keyboard (`data/eval_ood/redragon_missing_up_arrow.jpg`).

### V2 Hybrid Model (`models/best.pt`, Active)
- **V2 Dataset (`data/processed/keyboard-missing-key-v2/`):** `431` train (`168` unique-prefix V1 white-keyboard photos + `38` diverse AI defective keyboards + `75` defect-free intact negatives + `150` real-patch Copy-Paste images covering arrows, numpad, F-row, and letters), `116` valid (including `12` intact negatives and `6` unseen non-white defective images), and the preserved `82`-image V1 holdout `test` split.
- **Training run:** **YOLOv8n** at `imgsz=960`, `batch=16`, `seed=42` on Colab **Tesla T4 GPU** (`notebooks/training_colab_v2.ipynb`); early-stopped at epoch 37 with best weights from epoch 22 (`outputs/metrics/colab_v2/`).
- **Local evaluation (`python -m src.evaluate`):** Saved in [`outputs/metrics/evaluation_report.md`](outputs/metrics/evaluation_report.md) and [`outputs/metrics/evaluation_report.json`](outputs/metrics/evaluation_report.json):

| Model | Split | Images | Instances | Precision | Recall | F1 Score | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | Holdout Test (`test`) | 82 | 89 | 1.0000 | 0.9213 | 0.9591 | 0.9208 | 0.5782 |
| **V2** | Validation (`val`) | 116 | 106 | 0.9888 | 0.9717 | 0.9802 | 0.9615 | 0.5493 |
| **V2** | Holdout Test (`test`) | 82 | 89 | 1.0000 | 0.9213 | 0.9591 | 0.9208 | 0.5204 |

- **V2 Holdout test confusion counts (`conf=0.25..0.50`):** `TP=82`, `FP=0`, `FN=7` (`conf=0.15`: `TP=82`, `FP=1`, `FN=7`).
- **Local CPU speed (`imgsz=960`, `82` test images):** Mean `134.09 ms/image` (`7.46 FPS`, P95 `176.50 ms`).
- **Unseen OOD & Intact Negative Checks (`python -m src.predict` with 2D multi-scale tiling):**
  - `data/eval_ood/redragon_missing_two_keys.jpg` (`1024×575`, 9 tiled passes): **`FAIL`** — detected missing Up Arrow (`missing-key`, `28.56%` confidence, bbox `[747, 331, 789, 355]`, `0` borderline false positives). Note: the second missing keycap (Right Arrow) was not flagged above threshold in full-image tiling, showing why real handheld photos of the target keyboard remain valuable for future training.
  - `data/eval_ood/redragon_missing_up_arrow.jpg` (`1024×279`, 5 tiled passes): **`FAIL`** — detected missing Up Arrow (`missing-key`, `27.2%` confidence, bbox `[758, 189, 795, 217]`), plus 1 borderline `REVIEW?` box (`19.28%`) on a numpad glare scuff.
  - `data/external/real_negatives/redragon_intact.jpg` (`1600×474`, 4 tiled passes): **`PASS`** (`0` defects, `0` borderline detections).
  - `data/external/real_keyboards_voc/aukey12_jpeg.rf.44b23890cb1e3914ca10f07cadc13993.jpg` (`1516×474`, unseen intact RGB mechanical): **`PASS`** (`0` defects).
  - `data/external/real_keyboards_voc/empty62_jpg.rf.c53e5a5c56334bf6f11f4e315b3fc409.jpg` (`1204×802`, real desk background): **`PASS`** (`0` defects).
  - `ai_ok_01_black_rgb_full.jpg` & `ai_ok_06_white_office_membrane.jpg`: **`PASS`** (`0` defects).
- **Automated tests (`pytest -v`):** `9/9` passing (including 2D tiling/NMS and real `models/best.pt` inference).

### V3 Ablation (`models/best_v3.pt`, Archived)
- **Experiment:** Trained `yolov8s` (`imgsz=960`, 60 epochs) on `data/processed/keyboard-missing-key-v3/` (`589` train / `114` valid / `82` test, adding 16 VOC keyboards from `sample.zip` and synthetic LED bloom).
- **Result:** Scored `0.9950` Precision / `0.9913` Recall on V3 `val`, but dropped to `0.9878` Precision / `0.9101` Recall (`0.9474` F1) on the V1 holdout `test` split, dropped `redragon_missing_two_keys.jpg` to `16.18%` (`REVIEW`), and triggered a `52.39%` false positive on the blue LED underglow gap between `F5` and `6^` in `redragon_intact.jpg` due to synthetic LED-bloom Copy-Paste patches. Consequently, **V2 + 2D tiling remains the active production baseline (`models/best.pt`)**, while V3 is archived at `models/best_v3.pt`.

---

## 8. Known Limitations

1. **Zero defect-free images in dataset:** Every image in `keyboard-anomaly` contains at least one missing keycap; false-positive rates on intact keyboards cannot be quantified without collecting negative (defect-free) samples.
2. **Single keyboard model diversity:** Almost all dataset images show one mechanical keyboard model on a wooden desk. Generalization to black membrane keyboards, laptops, or conveyor-belt lighting requires additional training data.
3. **Inspection scope disclaimer:** A `PASS` result only indicates that no supported visual defects (`missing-key` in v0.1) were detected above the configured threshold. It does not guarantee freedom from electrical, mechanical, or unsupported visual defects.

---

## 9. Licensing Notes for Commercial Deployment

- **Dataset (`converter-8byzv/keyboard-anomaly`):** Licensed under **CC BY 4.0** (attribution required; commercial use permitted with attribution).
- **Ultralytics (`ultralytics`):** Dual-licensed under **AGPL-3.0** and commercial Enterprise licenses. For proprietary closed-source commercial deployment on factory lines, verify AGPL-3.0 compliance or obtain an Ultralytics commercial license (or export weights to ONNX/OpenCV DNN runtime without AGPL runtime dependencies where applicable).
- **PyTorch (`BSD-3-Clause`), OpenCV (`Apache 2.0`), Streamlit (`Apache 2.0`), NumPy / Pandas (`BSD-3-Clause`):** Permissive licenses suitable for commercial integration.

---

## 10. Future Improvements

- Collect 200+ defect-free keyboards and varied models/lighting from target factory lines.
- Expand YOLO classes to damaged, crooked/rotated, and discolored keycaps.
- Integrate OCR layout verification for misplaced/misprinted legends.
- Add PatchCore / EfficientAD anomaly scoring for unseen surface defects.
- Tune confidence threshold via `src/evaluate.py` to prioritize recall in production QC.
