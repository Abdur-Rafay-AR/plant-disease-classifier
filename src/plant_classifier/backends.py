"""Pluggable model backends (Keras .h5/.keras, ONNX Runtime, and explicit demo mode)."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np

from plant_classifier.config import AppConfig
from plant_classifier.gradcam import compute_keras_gradcam, compute_occlusion_saliency


class ModelNotFoundError(FileNotFoundError):
    """Raised when no model weights exist on disk and demo mode is disabled."""


class BackendUnavailableError(RuntimeError):
    """Raised when required ML runtime packages are missing for the selected model."""


class InferenceBackend(Protocol):
    name: str
    is_demo: bool
    input_size: tuple[int, int]

    def predict_batch(self, batch_tensor: np.ndarray) -> np.ndarray: ...

    def explain(
        self,
        batch_tensor: np.ndarray,
        class_index: int,
        baseline_prob: float,
    ) -> tuple[np.ndarray | None, str]: ...


class KerasBackend:
    """TensorFlow/Keras backend supporting .h5 and .keras models with Grad-CAM."""

    name = "tensorflow-keras"
    is_demo = False

    def __init__(self, model_path: Path, default_size: tuple[int, int] = (224, 224)) -> None:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise BackendUnavailableError(
                "TensorFlow is not installed. Install with "
                "`pip install 'plant-disease-classifier[tf]'` or run in --demo mode."
            ) from exc

        if not model_path.exists():
            raise ModelNotFoundError(
                f"Model file not found: {model_path}. Run `plant-classifier download-model` first."
            )

        self._model = tf.keras.models.load_model(str(model_path), compile=False)
        shape = getattr(self._model, "input_shape", None)
        if shape and len(shape) == 4 and shape[1] and shape[2]:
            self.input_size = (int(shape[2]), int(shape[1]))
        else:
            self.input_size = default_size

    def predict_batch(self, batch_tensor: np.ndarray) -> np.ndarray:
        preds = self._model.predict(batch_tensor, verbose=0)
        return _ensure_probabilities(np.asarray(preds, dtype=np.float32))

    def explain(
        self,
        batch_tensor: np.ndarray,
        class_index: int,
        baseline_prob: float,
    ) -> tuple[np.ndarray | None, str]:
        heatmap = compute_keras_gradcam(self._model, batch_tensor, class_index)
        if heatmap is not None:
            return heatmap, "gradcam"
        return (
            compute_occlusion_saliency(
                self.predict_batch, batch_tensor, class_index, baseline_prob
            ),
            "occlusion",
        )


class OnnxBackend:
    """Lightweight ONNX Runtime backend with batched occlusion explainability."""

    name = "onnxruntime"
    is_demo = False

    def __init__(self, model_path: Path, default_size: tuple[int, int] = (224, 224)) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise BackendUnavailableError(
                "ONNX Runtime is not installed. Install with "
                "`pip install 'plant-disease-classifier[onnx]'`."
            ) from exc

        if not model_path.exists():
            raise ModelNotFoundError(f"ONNX model file not found: {model_path}")

        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        self._nchw = len(shape) == 4 and shape[1] == 3
        if len(shape) == 4:
            if self._nchw and isinstance(shape[2], int) and isinstance(shape[3], int):
                self.input_size = (shape[3], shape[2])
            elif isinstance(shape[1], int) and isinstance(shape[2], int):
                self.input_size = (shape[2], shape[1])
            else:
                self.input_size = default_size
        else:
            self.input_size = default_size

    def predict_batch(self, batch_tensor: np.ndarray) -> np.ndarray:
        tensor = batch_tensor.astype(np.float32)
        if self._nchw:
            tensor = np.transpose(tensor, (0, 3, 1, 2))
        outputs = self._session.run(None, {self._input_name: tensor})
        return _ensure_probabilities(np.asarray(outputs[0], dtype=np.float32))

    def explain(
        self,
        batch_tensor: np.ndarray,
        class_index: int,
        baseline_prob: float,
    ) -> tuple[np.ndarray | None, str]:
        heatmap = compute_occlusion_saliency(
            self.predict_batch, batch_tensor, class_index, baseline_prob
        )
        return heatmap, "occlusion"


class DemoBackend:
    """Deterministic image-derived heuristic simulator for UI/API testing without TF weights."""

    name = "demo-simulator"
    is_demo = True

    def __init__(self, num_classes: int = 38, input_size: tuple[int, int] = (224, 224)) -> None:
        self.num_classes = num_classes
        self.input_size = input_size

    def predict_batch(self, batch_tensor: np.ndarray) -> np.ndarray:
        results = []
        for sample in batch_tensor:
            r = sample[:, :, 0]
            g = sample[:, :, 1]
            b = sample[:, :, 2]

            green_ratio = float(np.mean(g - 0.5 * (r + b)))
            brown_spot_ratio = float(np.mean((r > g) & (r > 0.35) & (b < 0.35)))
            bright_mildew = float(np.mean((r > 0.72) & (g > 0.72) & (b > 0.72)))

            seed_val = int(np.sum(sample[::16, ::16, :]) * 1000) % self.num_classes
            logits = np.full(self.num_classes, -2.5, dtype=np.float32)
            # Bias plausible PlantVillage indices based on gross color ratios
            if green_ratio > 0.08 and brown_spot_ratio < 0.08:
                primary = 37  # Tomato___healthy
                logits[3] = 1.4  # Apple___healthy
                logits[14] = 1.1  # Grape___healthy
            elif bright_mildew > 0.18:
                primary = 25  # Squash___Powdery_mildew
                logits[5] = 1.6  # Cherry powdery mildew
            elif brown_spot_ratio > 0.12:
                primary = 29  # Tomato___Early_blight
                logits[20] = 1.8  # Potato___Early_blight
                logits[0] = 1.2  # Apple___Apple_scab
            else:
                primary = seed_val

            logits[primary] = 3.2
            logits[(primary + 5) % self.num_classes] = 0.6
            results.append(_softmax(logits))
        return np.stack(results, axis=0)

    def explain(
        self,
        batch_tensor: np.ndarray,
        class_index: int,
        baseline_prob: float,
    ) -> tuple[np.ndarray | None, str]:
        # Highlight chlorotic/necrotic contrast regions for realistic UI preview
        img = batch_tensor[0]
        r, g = img[:, :, 0], img[:, :, 1]
        anomaly = np.clip(np.abs(r - g) + np.maximum(0.0, 0.55 - g), 0.0, 1.5)
        h, w = anomaly.shape
        down = anomaly.reshape(16, h // 16, 16, w // 16).mean(axis=(1, 3))
        max_v = float(down.max())
        if max_v > 0:
            down = down / max_v
        return down.astype(np.float32), "simulated-saliency"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


def _ensure_probabilities(raw: np.ndarray) -> np.ndarray:
    if raw.ndim == 1:
        raw = raw[None, :]
    row_sums = np.sum(raw, axis=-1, keepdims=True)
    is_prob = np.all(raw >= -1e-5) and np.allclose(row_sums, 1.0, atol=1e-2)
    if is_prob:
        clipped = np.clip(raw, 0.0, 1.0)
        return clipped / np.maximum(np.sum(clipped, axis=-1, keepdims=True), 1e-8)
    return np.stack([_softmax(row) for row in raw], axis=0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(cfg: AppConfig, force: bool = False) -> Path:
    """Download the default pretrained PlantVillage Keras model and verify SHA-256."""
    dest = cfg.resolve_path(cfg.model.path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and (
        not cfg.model.sha256 or sha256_file(dest) == cfg.model.sha256
    ):
        return dest

    tmp_dest = dest.with_suffix(".download")
    urllib.request.urlretrieve(cfg.model.download_url, tmp_dest)
    if cfg.model.sha256:
        actual = sha256_file(tmp_dest)
        if actual != cfg.model.sha256:
            tmp_dest.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded model checksum mismatch: expected {cfg.model.sha256}, got {actual}"
            )
    tmp_dest.replace(dest)
    return dest


def create_backend(cfg: AppConfig, demo: bool = False) -> InferenceBackend:
    """Select the active inference backend based on configuration and installed runtimes."""
    if demo:
        return DemoBackend(num_classes=cfg.model.num_classes, input_size=cfg.model.input_size)

    onnx_path = cfg.resolve_path(cfg.model.onnx_path)
    keras_path = cfg.resolve_path(cfg.model.path)

    if keras_path.exists():
        try:
            return KerasBackend(keras_path, default_size=cfg.model.input_size)
        except BackendUnavailableError:
            if onnx_path.exists():
                return OnnxBackend(onnx_path, default_size=cfg.model.input_size)
            raise

    if onnx_path.exists():
        return OnnxBackend(onnx_path, default_size=cfg.model.input_size)

    raise ModelNotFoundError(
        f"No model found at {keras_path} or {onnx_path}. "
        "Run `plant-classifier download-model` or pass `--demo`."
    )
