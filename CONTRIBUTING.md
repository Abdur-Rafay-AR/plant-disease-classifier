# Contributing to Plant Disease Classifier

Thank you for contributing!

## Development Setup

1. Install the package in editable mode with dev tools:
   ```bash
   pip install -e ".[dev]"
   ```
   Add `[tf]` if you want local Keras/TensorFlow inference and Grad-CAM, or `[onnx]` for ONNX Runtime.

2. Build the React frontend:
   ```bash
   cd web
   npm install
   npm run build
   ```
   For live HMR during frontend development, run `npm run dev` inside `web/` alongside `plant-classifier serve --demo` (or live weights).

3. Verify lint and tests before opening a pull request:
   ```bash
   ruff check src tests
   pytest -v
   ```
