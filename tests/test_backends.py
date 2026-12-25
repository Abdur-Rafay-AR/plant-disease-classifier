"""Tests for PyTorch-H5 backend and real .h5 model end-to-end inference."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from plant_classifier.backends import TorchH5Backend
from plant_classifier.config import load_config
from plant_classifier.predictor import PlantDiseasePredictor

HAS_TORCH_H5 = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("h5py") is not None
)
MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "Plant_Disease_Detection.h5"


@pytest.mark.skipif(not HAS_TORCH_H5, reason="torch and h5py not installed")
def test_torch_h5_backend_loads_synthetic_sequential_h5(tmp_path: Path) -> None:
    import h5py

    h5_path = tmp_path / "tiny_seq.h5"
    model_cfg = {
        "class_name": "Sequential",
        "config": {
            "name": "tiny",
            "layers": [
                {
                    "class_name": "InputLayer",
                    "config": {"batch_input_shape": [None, 16, 16, 3], "name": "in"},
                },
                {
                    "class_name": "Conv2D",
                    "config": {
                        "name": "conv_a",
                        "filters": 4,
                        "kernel_size": [3, 3],
                        "strides": [1, 1],
                        "padding": "valid",
                        "activation": "relu",
                        "use_bias": True,
                    },
                },
                {
                    "class_name": "MaxPooling2D",
                    "config": {"name": "pool_a", "pool_size": [2, 2], "strides": [2, 2]},
                },
                {"class_name": "Flatten", "config": {"name": "flat"}},
                {
                    "class_name": "Dense",
                    "config": {"name": "head", "units": 38, "activation": "softmax"},
                },
            ],
        },
    }

    rng = np.random.default_rng(7)
    with h5py.File(h5_path, "w") as fh:
        fh.attrs["model_config"] = json.dumps(model_cfg)
        mw = fh.create_group("model_weights")
        cg = mw.create_group("conv_a").create_group("conv_a")
        cg.create_dataset("kernel:0", data=rng.normal(0, 0.1, (3, 3, 3, 4)).astype(np.float32))
        cg.create_dataset("bias:0", data=np.zeros(4, dtype=np.float32))
        # (16 - 2) // 2 = 7 => 7 * 7 * 4 = 196
        dg = mw.create_group("head").create_group("head")
        dg.create_dataset("kernel:0", data=rng.normal(0, 0.1, (196, 38)).astype(np.float32))
        dg.create_dataset("bias:0", data=np.zeros(38, dtype=np.float32))

    backend = TorchH5Backend(h5_path)
    assert backend.input_size == (16, 16)

    batch = np.ones((1, 16, 16, 3), dtype=np.float32) * 0.5
    probs = backend.predict_batch(batch)
    assert probs.shape == (1, 38)
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-4)

    heatmap, method = backend.explain(batch, int(np.argmax(probs[0])), float(np.max(probs[0])))
    assert method == "gradcam"
    assert heatmap is not None
    assert heatmap.shape == (14, 14)


@pytest.mark.skipif(
    not (HAS_TORCH_H5 and MODEL_PATH.exists()),
    reason="Real .h5 weights or torch+h5py not available",
)
def test_real_plant_disease_h5_end_to_end() -> None:
    cfg = load_config()
    predictor = PlantDiseasePredictor(config=cfg, demo=False)
    assert predictor.backend.is_demo is False
    assert predictor.backend.input_size == (224, 224)

    buf = io.BytesIO()
    Image.new("RGBA", (320, 160), (42, 138, 48, 255)).save(buf, format="PNG")
    result = predictor.predict(buf.getvalue(), include_explainability=True, top_k=5)

    assert len(result.top_predictions) == 5
    assert 0.0 <= result.confidence <= 1.0
    assert result.explainability_method == "gradcam"
    assert result.overlay_data_url is not None
    assert result.overlay_data_url.startswith("data:image/png;base64,")

    import base64

    raw_overlay = base64.b64decode(result.overlay_data_url.split(",", 1)[1])
    overlay_img = Image.open(io.BytesIO(raw_overlay))
    assert overlay_img.size == (320, 160)

    assert result.heatmap_data_url is not None
    raw_hm = base64.b64decode(result.heatmap_data_url.split(",", 1)[1])
    hm_img = Image.open(io.BytesIO(raw_hm))
    assert hm_img.mode == "RGBA"
    assert hm_img.size == (320, 160)
