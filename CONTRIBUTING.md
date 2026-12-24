# Contributing to Plant Disease Classifier

## Why This Codebase Is Structured This Way

Rather than mixing model I/O, UI rendering, and hardcoded labels in one script, the repository separates:
- **Deterministic preprocessing & uncertainty scoring** (`preprocessing.py`, `predictor.py`) from **model runtimes** (`backends.py`: Keras `.h5`/`.keras`, ONNX Runtime, and `--demo`).
- **Explainability** (`gradcam.py`) as an explicit post-inference stage returning base64 PNG overlays.
- **Agronomic domain knowledge** (`assets/disease_catalog.json` + `knowledge.py`) so adding recommendations or updating symptoms requires zero Python or React changes.
- **A compiled React + TypeScript SPA** (`web/` → `src/plant_classifier/static/`) served by FastAPI so end users do not need Node.js installed to launch the UI.

## Development Setup

1. Create a virtual environment and install the package with dev (and optionally TensorFlow) extras:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -e ".[dev,tf]"
   ```

2. Build the React frontend:
   ```bash
   cd web
   npm install
   npm run build
   ```
   For live HMR during frontend work, run `npm run dev` inside `web/` alongside `plant-classifier serve` (or `--demo`).

3. Verify lint and tests before opening a pull request:
   ```bash
   ruff check src tests
   pytest -v
   ```
