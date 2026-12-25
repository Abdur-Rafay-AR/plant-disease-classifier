"""Tests for temperature-scaling calibration and calibrated predictor reporting."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from plant_classifier.calibration import (
    CalibrationProfile,
    compute_nll,
    fit_temperature,
    load_calibration,
    save_calibration,
    scale_probabilities,
)
from plant_classifier.config import load_config
from plant_classifier.predictor import PlantDiseasePredictor
from plant_classifier.server import create_app


class _OverconfidentBackend:
    name = "overconfident-stub"
    is_demo = False
    input_size = (224, 224)

    def predict_batch(self, batch_tensor: np.ndarray) -> np.ndarray:
        probs = np.full((batch_tensor.shape[0], 38), 1e-6, dtype=np.float32)
        probs[:, 30] = 0.999963  # Tomato___Late_blight
        probs /= probs.sum(axis=-1, keepdims=True)
        return probs

    def explain(
        self,
        batch_tensor: np.ndarray,
        class_index: int,
        baseline_prob: float,
    ) -> tuple[np.ndarray | None, str]:
        return None, "none"


def test_fit_temperature_softens_overconfident_logits() -> None:
    rng = np.random.default_rng(11)
    n = 120
    logits = rng.normal(0.0, 1.0, size=(n, 5)).astype(np.float32)
    labels = rng.integers(0, 5, size=n)
    # Artificially inflate logit magnitude on mostly-right + 20% noisy samples
    for i in range(n):
        target = int(labels[i]) if i % 5 != 0 else int((labels[i] + 1) % 5)
        logits[i, target] += 8.0

    temp, nll_before, nll_after = fit_temperature(logits, labels)
    assert temp > 1.2
    assert nll_after < nll_before
    assert compute_nll(logits, labels, temp) == nll_after


def test_calibration_profile_roundtrip_and_predictor_flag(tmp_path: Path) -> None:
    cal_path = tmp_path / "calibration.json"
    assert load_calibration(cal_path).calibrated is False

    profile = CalibrationProfile(
        calibrated=True,
        temperature=2.5,
        nll_before=0.9,
        nll_after=0.4,
        source="unit_test",
    )
    save_calibration(profile, cal_path)
    loaded = load_calibration(cal_path)
    assert loaded.calibrated is True
    assert loaded.temperature == 2.5

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (50, 140, 60)).save(buf, format="PNG")

    cfg = load_config()
    uncal_pred = PlantDiseasePredictor(
        config=cfg,
        backend=_OverconfidentBackend(),
        calibration=CalibrationProfile(calibrated=False, temperature=1.0),
    )
    uncal_res = uncal_pred.predict(buf.getvalue(), include_explainability=False)
    assert uncal_res.is_calibrated is False
    assert uncal_res.confidence > 0.999

    cal_pred = PlantDiseasePredictor(
        config=cfg,
        backend=_OverconfidentBackend(),
        calibration=loaded,
    )
    cal_res = cal_pred.predict(buf.getvalue(), include_explainability=False)
    assert cal_res.is_calibrated is True
    assert cal_res.temperature == 2.5
    assert cal_res.confidence < uncal_res.confidence
    assert cal_res.normalized_entropy > uncal_res.normalized_entropy


def test_scale_probabilities_identity_at_temp_one() -> None:
    probs = np.array([[0.7, 0.2, 0.1]], dtype=np.float32)
    out = scale_probabilities(probs, 1.0)
    assert np.allclose(out, probs)


def test_calibration_json_auto_discovered_from_disk_and_api(tmp_path: Path) -> None:
    cal_path = tmp_path / "calibration.json"
    save_calibration(
        CalibrationProfile(
            calibrated=True,
            temperature=3.0,
            nll_before=1.1,
            nll_after=0.5,
            source="validation_split",
        ),
        cal_path,
    )

    cfg = load_config()
    cfg.model.calibration_path = cal_path
    predictor = PlantDiseasePredictor(config=cfg, backend=_OverconfidentBackend())
    assert predictor.calibration.calibrated is True
    assert predictor.calibration.temperature == 3.0

    app = create_app(config=cfg, predictor=predictor)
    client = TestClient(app)
    health = client.get("/api/health").json()
    assert health["is_calibrated"] is True
    assert health["temperature"] == 3.0

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (50, 140, 60)).save(buf, format="PNG")
    res = client.post(
        "/api/predict?explain=false",
        files={"file": ("leaf.png", buf.getvalue(), "image/png")},
    ).json()
    assert res["is_calibrated"] is True
    assert res["temperature"] == 3.0
    assert res["confidence"] < 0.99


@pytest.mark.skipif(
    not (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("h5py") is not None
        and (Path(__file__).resolve().parents[1] / "model" / "Plant_Disease_Detection.h5").exists()
    ),
    reason="Real .h5 weights or torch+h5py not available",
)
def test_calibration_json_scales_real_h5_logits_end_to_end(tmp_path: Path) -> None:
    cal_path = tmp_path / "calibration.json"
    save_calibration(
        CalibrationProfile(calibrated=True, temperature=4.0, source="e2e_test"),
        cal_path,
    )

    cfg_uncal = load_config()
    cfg_uncal.model.calibration_path = tmp_path / "missing.json"
    pred_uncal = PlantDiseasePredictor(config=cfg_uncal, demo=False)

    cfg_cal = load_config()
    cfg_cal.model.calibration_path = cal_path
    pred_cal = PlantDiseasePredictor(config=cfg_cal, demo=False)

    buf = io.BytesIO()
    Image.new("RGB", (224, 149), (80, 120, 65)).save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    res_uncal = pred_uncal.predict(raw_bytes, include_explainability=False)
    res_cal = pred_cal.predict(raw_bytes, include_explainability=False)

    assert res_uncal.is_calibrated is False
    assert res_uncal.is_uncertain is True
    assert res_cal.is_calibrated is True
    assert res_cal.temperature == 4.0
    assert res_cal.confidence < res_uncal.confidence
    assert res_cal.normalized_entropy > res_uncal.normalized_entropy
