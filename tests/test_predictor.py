"""Tests for predictor uncertainty, occlusion explainability, and batch triage."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from plant_classifier.batch import render_markdown_report, run_batch_folder, summarize_results
from plant_classifier.calibration import CalibrationProfile
from plant_classifier.config import load_config
from plant_classifier.gradcam import compute_occlusion_saliency
from plant_classifier.predictor import PlantDiseasePredictor


class _StubBackend:
    name = "stub-backend"
    is_demo = False
    input_size = (224, 224)

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs.astype(np.float32)

    def predict_batch(self, batch_tensor: np.ndarray) -> np.ndarray:
        return np.repeat(self._probs[None, :], batch_tensor.shape[0], axis=0)

    def explain(
        self,
        batch_tensor: np.ndarray,
        class_index: int,
        baseline_prob: float,
    ) -> tuple[np.ndarray | None, str]:
        heatmap = compute_occlusion_saliency(
            self.predict_batch, batch_tensor, class_index, baseline_prob, grid_size=4
        )
        return heatmap, "occlusion"


def _make_png_bytes(color: tuple[int, int, int] = (40, 160, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def test_predictor_confident_prediction_and_explainability() -> None:
    cfg = load_config()
    probs = np.full(38, 0.001, dtype=np.float32)
    probs[37] = 0.963  # Tomato___healthy
    probs = probs / probs.sum()

    predictor = PlantDiseasePredictor(
        config=cfg,
        backend=_StubBackend(probs),
        calibration=CalibrationProfile(calibrated=True, temperature=1.0),
    )
    result = predictor.predict(_make_png_bytes(), include_explainability=True, top_k=5)

    assert result.raw_class == "Tomato___healthy"
    assert result.knowledge.is_healthy is True
    assert result.is_calibrated is True
    assert result.is_uncertain is False
    assert len(result.top_predictions) == 5
    assert result.explainability_method == "occlusion"
    assert result.overlay_data_url is not None
    assert result.overlay_data_url.startswith("data:image/png;base64,")


def test_uncalibrated_predictor_fails_closed_even_at_high_softmax() -> None:
    cfg = load_config()
    probs = np.full(38, 1e-5, dtype=np.float32)
    probs[37] = 0.999
    probs = probs / probs.sum()

    predictor = PlantDiseasePredictor(
        config=cfg,
        backend=_StubBackend(probs),
        calibration=CalibrationProfile(calibrated=False, temperature=1.0),
    )
    result = predictor.predict(_make_png_bytes(), include_explainability=False)

    assert result.is_calibrated is False
    assert result.is_uncertain is True
    assert result.uncertainty_reason is not None
    assert "Uncalibrated weights" in result.uncertainty_reason


def test_predictor_flags_uncertain_uniform_distribution() -> None:
    cfg = load_config()
    probs = np.full(38, 1.0 / 38.0, dtype=np.float32)
    predictor = PlantDiseasePredictor(
        config=cfg,
        backend=_StubBackend(probs),
        calibration=CalibrationProfile(calibrated=True, temperature=1.0),
    )
    result = predictor.predict(_make_png_bytes(), include_explainability=False)

    assert result.is_uncertain is True
    assert result.uncertainty_reason is not None
    assert "Low certainty" in result.uncertainty_reason


def test_batch_folder_handles_mixed_valid_and_corrupt_files(tmp_path: Path) -> None:
    (tmp_path / "leaf_a.png").write_bytes(_make_png_bytes())
    (tmp_path / "leaf_b.JPG").write_bytes(_make_png_bytes((150, 90, 40)))
    (tmp_path / "corrupt.jpg").write_bytes(b"corrupt")

    out_dir = tmp_path / "reports"
    cfg = load_config()
    predictor = PlantDiseasePredictor(config=cfg, demo=True)
    summary = run_batch_folder(predictor, tmp_path, out_dir)

    assert summary.total_images == 3
    assert summary.successful == 2
    assert summary.failed == 1
    assert any(out_dir.glob("predictions_*.json"))
    assert any(out_dir.glob("predictions_*.csv"))
    assert any(out_dir.glob("summary_report_*.md"))


def test_markdown_report_handles_zero_successful_predictions() -> None:
    summary = summarize_results([{"filename": "bad.jpg", "error": "decode error"}])
    report = render_markdown_report(summary)
    assert "Successful Predictions:** 0 (0.0%)" in report
    assert "Healthy:** 0 (0.0%)" in report
    assert "if successful_predictions" not in report
