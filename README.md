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

## Overview

Plant Disease Classifier diagnoses **38 crop–disease classes** across 14 plant species from leaf photography. It combines an EXIF-aware, RGBA-safe preprocessing pipeline, pluggable **TensorFlow/Keras** and **ONNX Runtime** inference backends, **Grad-CAM / occlusion saliency** overlays, uncertainty quantification, and an agronomic field guide into a single installable Python package with a compiled React diagnostic workbench.

### What Was Upgraded in v2.0

- **React 19 + TypeScript + Tailwind UI** served directly by **FastAPI**, replacing the single-file Streamlit prototype.
- **Visual Explainability**: Real **Grad-CAM** lesion activation heatmaps on Keras CNN models (with batched occlusion sensitivity fallback on ONNX), viewed via an interactive **Split Wipe Slider**, **Opacity Overlay**, or **Side-by-Side** view.
- **Uncertainty & Out-of-Distribution Guard**: Flags predictions when confidence, top-1 vs. top-2 margin, or normalized Shannon entropy indicates an ambiguous or non-leaf image.
- **38-Class Pathology Catalog** ([`assets/disease_catalog.json`](assets/disease_catalog.json)): Maps every PlantVillage class to its scientific pathogen, pathogen class (`Fungal`, `Bacterial`, `Oomycete`, `Viral`, `Pest`), severity rating, visual symptoms, and management steps.
- **Clean Transfer-Learning Pipeline**: Two-stage `MobileNetV2` / `EfficientNetB0` training with strictly unaugmented validation splits and consistent `{idx: class_name}` metadata.

---

## Quick Start

### 1. Install Package

```bash
git clone https://github.com/Abdur-Rafay-AR/plant-disease-classifier.git
cd plant-disease-classifier

# Core server + CLI + React UI bundle
pip install -e .

# With TensorFlow/Keras backend (for .h5 / .keras models & Grad-CAM)
pip install -e ".[tf]"
```

### 2. Fetch Pretrained Model Weights (SHA-256 Verified)

```bash
plant-classifier download-model
```

This downloads `Plant_Disease_Detection.h5` (174 MB) into `model/` and verifies its SHA-256 digest (`1cf28041d59a6b78b1fa6c263a876388d9964ee2d83eed1147e6d83f7cd06718`).

### 3. Launch the Workbench

```bash
# Live inference with downloaded model weights
plant-classifier serve --open

# Or preview the full UI/API without TensorFlow weights installed
plant-classifier serve --demo --open
```

On Windows, you can also double-click `run-local.cmd`.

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
├── tests/                          # Pytest unit & FastAPI integration tests
├── .github/workflows/ci.yml        # Ruff + pytest (Python 3.10–3.12) + Vite build
├── config.json
├── pyproject.toml
└── run-local.cmd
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

## Acknowledgments

- Pretrained 38-class PlantVillage weights courtesy of [Mukku27/Plant_Disease_Detection](https://github.com/Mukku27/Plant_Disease_Detection).

## License

[MIT](LICENSE)
