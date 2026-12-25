<div align="center">
  <img src="assets/logo.svg" alt="Plant Disease Classifier logo" width="110" />

  <h1>Plant Disease Classifier</h1>

  <p>
    <strong>Botanical pathology diagnostic workbench with Grad-CAM lesion attribution, uncertainty scoring, batch triage, and a React + FastAPI web UI.</strong>
  </p>

  <p>
    <a href="https://github.com/Abdur-Rafay-AR/plant-disease-classifier/actions/workflows/ci.yml">
      <img src="https://github.com/Abdur-Rafay-AR/plant-disease-classifier/actions/workflows/ci.yml/badge.svg" alt="CI" />
    </a>
    <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/React-19%20%2B%20TypeScript-06b6d4.svg" alt="React 19 + TypeScript" />
    <img src="https://img.shields.io/badge/FastAPI-Backend-10b981.svg" alt="FastAPI" />
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" />
    </a>
  </p>
</div>

---

## Why This Exists

Most PlantVillage demos are thin Streamlit wrappers around `argmax(model.predict(...))`: they crash on transparent `RGBA` PNGs or EXIF-rotated phone photos, confidently misclassify non-leaf objects into one of 38 crop diseases without warning, and offer zero visual evidence of *what* the network saw. **Plant Disease Classifier** turns that baseline into a diagnostic workbench: every prediction runs through an EXIF/RGB-safe preprocessing pipeline, surfaces **calibrated uncertainty checks** (confidence, top-2 margin, and normalized Shannon entropy), renders **Grad-CAM lesion attribution maps** so you can verify the model is focusing on foliar lesions rather than background noise, and pairs the diagnosis with a structured **38-class pathology & management catalog**, multi-image **batch triage**, and a clean **two-stage transfer-learning trainer** (`MobileNetV2` / `EfficientNetB0`).

---

## Key Capabilities

- **React 19 + TypeScript + Tailwind UI** served directly by **FastAPI** (with a prebuilt static bundle so `plant-classifier serve` works without Node.js).
- **Visual Explainability**: Grad-CAM activation heatmaps over the final convolutional feature map for Keras models (and batched occlusion saliency for ONNX), inspectable via an interactive **Split Wipe Slider**, **Opacity Overlay**, or **Side-by-Side** view.
- **Uncertainty & Out-of-Distribution Guard**: Flags low-certainty scans whenever top-1 confidence `< 60%`, top-2 margin `< 15%`, or normalized entropy `> 0.55`.
- **38-Class Pathology Catalog** ([`assets/disease_catalog.json`](assets/disease_catalog.json)): Maps every PlantVillage label to its causal pathogen, pathogen class (`Fungal`, `Bacterial`, `Oomycete`, `Viral`, `Pest`), severity rating, visual symptoms, and recommended field actions.
- **Reproducible Transfer-Learning Pipeline**: Two-stage `MobileNetV2` / `EfficientNetB0` training in [`src/plant_classifier/train.py`](src/plant_classifier/train.py) with unaugmented validation splits, label smoothing, automatic post-hoc **temperature scaling** (`model/calibration.json`), and consistent `{idx: class_name}` index generation.

---

## Known Limitations & Calibration

- **Uncalibrated Upstream Weights**: The default downloadable weights (`Plant_Disease_Detection.h5`) are trained on the **PlantVillage** dataset (clean, uniform lab-background leaf images) without temperature scaling or label smoothing. On wild-background, busy-foliage, or out-of-distribution photos, raw softmax scores can saturate to **`100.0%` / `0.00` entropy** even when the prediction is uncertain or wrong.
- **Honest Uncertainty Reporting**: Until a `model/calibration.json` profile is generated (automatically produced by `plant-classifier train` via NLL-minimizing temperature scaling on the unaugmented validation split), the UI, CLI, and `/api/health` explicitly surface **`Uncalibrated`** status and label scores as **Raw Softmax** rather than calibrated probabilities. Use the Grad-CAM overlay to visually inspect whether the model is attending to actual lesions.

---

## Quick Start

### 1. Install Package

```bash
git clone https://github.com/Abdur-Rafay-AR/plant-disease-classifier.git
cd plant-disease-classifier

# Create an isolated virtual environment (recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# Install core server + CLI + PyTorch-H5 loader (recommended, lightweight, works on Windows Smart App Control)
pip install -e ".[torch]"

# Or install with TensorFlow/Keras backend instead
pip install -e ".[tf]"
```

### 2. Fetch Pretrained Model Weights (SHA-256 Verified)

```bash
plant-classifier download-model
```

This downloads `Plant_Disease_Detection.h5` (174 MB) into `model/` from [`Mukku27/Plant_Disease_Detection`](https://github.com/Mukku27/Plant_Disease_Detection) and verifies its SHA-256 digest (`1cf28041d59a6b78b1fa6c263a876388d9964ee2d83eed1147e6d83f7cd06718`).

### 3. Launch & Inspect the UI

```bash
# Live inference against model/Plant_Disease_Detection.h5
plant-classifier serve --open

# Or preview the full UI/API without TensorFlow weights installed
plant-classifier serve --demo --open
```

Then open **`http://127.0.0.1:8000`** in your browser. On Windows, you can also run `run-local.cmd` (which automatically uses `.venv\Scripts\python.exe` if present).

---

## Web Workbench Features

1. **Single Scan**:
   - Upload via drag-and-drop, file picker, **clipboard paste (`Ctrl+V`)**, or **live camera capture**.
   - Handles `.png` (`RGBA` / palette), `.jpg`, `.webp`, `.bmp`, and `.tiff` images with automatic EXIF orientation correction.
   - Interactive **Split / Overlay / Side-by-Side** Grad-CAM viewer, top-5 differential probabilities, uncertainty metrics, agronomic field guide, session scan history, and 1-click JSON export.
2. **Batch Triage**:
   - Process up to 50 images per batch in the browser with status filtering (`Diseased`, `Healthy`, `Uncertain`, `Errors`) and 1-click CSV / JSON export.
3. **Disease Atlas**:
   - Searchable reference browser across all 38 supported crop-disease pairs, filterable by crop and pathogen type.

---

## CLI Reference

```bash
# Check Python runtimes, model SHA-256, catalog, and UI bundle
plant-classifier doctor

# Diagnose a single image
plant-classifier predict path/to/leaf.jpg --top-k 5

# Batch triage a folder into JSON, CSV, and Markdown summary reports
plant-classifier batch path/to/folder --output batch_results --recursive

# List all 38 supported classes (optionally filter by crop)
plant-classifier classes --crop Tomato

# Train a two-stage MobileNetV2 or EfficientNetB0 transfer-learning model
plant-classifier train path/to/dataset --backbone mobilenet_v2
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Runtime backend, model input size, class count, thresholds |
| `GET` | `/api/classes` | Full 38-class pathology catalog and crop list |
| `POST` | `/api/predict` | Single-image diagnosis (`explain=true`, `top_k=5`) |
| `POST` | `/api/predict/batch` | Multi-image triage summary (up to 50 images) |

---

## Project Structure

```text
plant-disease-classifier/
├── assets/
│   ├── class_indices.json          # 38 PlantVillage index-to-label mappings
│   ├── disease_catalog.json        # Pathogen, symptom & management knowledge base
│   └── logo.svg                    # Project icon
├── src/plant_classifier/
│   ├── config.py                   # Typed config loader (config.json + env overrides)
│   ├── knowledge.py                # Label parser & pathology catalog lookup
│   ├── preprocessing.py            # EXIF-aware, RGB-safe in-memory preprocessing
│   ├── gradcam.py                  # Keras Grad-CAM & batched occlusion saliency
│   ├── backends.py                 # Keras, ONNX Runtime, Demo backends + SHA-256 downloader
│   ├── predictor.py                # Confidence, margin & entropy uncertainty scoring
│   ├── batch.py                    # Folder triage & JSON/CSV/Markdown reporting
│   ├── train.py                    # Two-stage transfer-learning training pipeline
│   ├── server.py                   # FastAPI application + static SPA serving
│   ├── cli.py                      # Typer + Rich CLI
│   └── static/                     # Compiled React production bundle
├── web/                            # React 19 + TypeScript + Vite + Tailwind v4 source
├── tests/                          # Pytest unit, Keras/Grad-CAM, & FastAPI integration tests
├── .github/workflows/ci.yml        # Ruff + pytest (Python 3.10–3.12) + Vite build
├── config.json
├── pyproject.toml
├── run-local.cmd
└── THIRD_PARTY_NOTICES.md
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

To develop the frontend with Vite hot reload alongside the FastAPI backend:

```bash
# Terminal 1
plant-classifier serve --demo

# Terminal 2
cd web && npm install && npm run dev
```

---

## Model Provenance & Attribution

- **Pretrained Weights**: The default 38-class CNN weights (`Plant_Disease_Detection.h5`, trained on the PlantVillage dataset) originate from [Mukku27/Plant_Disease_Detection](https://github.com/Mukku27/Plant_Disease_Detection) by Mukesh Vemulapalli, licensed under the **MIT License** (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- **Original Workbench & Pipeline**: All application architecture, EXIF/RGBA preprocessing, uncertainty quantification, Grad-CAM / occlusion attribution, pathology catalog, FastAPI server, React/TypeScript UI, CLI, test suite, and the two-stage transfer-learning training pipeline in this repository are original work licensed under the [MIT License](LICENSE).
