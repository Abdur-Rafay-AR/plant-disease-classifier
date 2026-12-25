"""Pluggable model backends (Keras, PyTorch-H5, ONNX Runtime, and explicit demo mode)."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np

from plant_classifier.config import AppConfig
from plant_classifier.gradcam import (
    compute_keras_gradcam,
    compute_occlusion_saliency,
    compute_torch_gradcam,
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when no model weights exist on disk and demo mode is disabled."""


class BackendUnavailableError(RuntimeError):
    """Raised when required ML runtime packages cannot load for the selected model."""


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
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError(f"TensorFlow runtime unavailable: {exc}") from exc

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


class TorchH5Backend:
    """PyTorch + h5py loader for Keras Sequential .h5 CNNs with autograd Grad-CAM."""

    name = "pytorch-h5"
    is_demo = False

    def __init__(self, model_path: Path, default_size: tuple[int, int] = (224, 224)) -> None:
        try:
            import h5py
            import torch
            import torch.nn as nn
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError(
                f"PyTorch/h5py runtime unavailable: {exc}"
            ) from exc

        if not model_path.exists():
            raise ModelNotFoundError(f"Model file not found: {model_path}")

        self._torch = torch
        self._model, self.input_size = _build_torch_from_keras_h5(
            model_path, h5py, torch, nn, default_size
        )
        self._model.eval()

    def predict_batch(self, batch_tensor: np.ndarray) -> np.ndarray:
        torch = self._torch
        nchw = np.transpose(batch_tensor, (0, 3, 1, 2)).astype(np.float32)
        with torch.no_grad():
            out = self._model(torch.from_numpy(nchw)).cpu().numpy()
        return _ensure_probabilities(np.asarray(out, dtype=np.float32))

    def predict_logits_batch(self, batch_tensor: np.ndarray) -> np.ndarray:
        torch = self._torch
        nchw = np.transpose(batch_tensor, (0, 3, 1, 2)).astype(np.float32)
        with torch.no_grad():
            logits = self._model.forward_logits(torch.from_numpy(nchw)).cpu().numpy()
        return np.asarray(logits, dtype=np.float32)

    def explain(
        self,
        batch_tensor: np.ndarray,
        class_index: int,
        baseline_prob: float,
    ) -> tuple[np.ndarray | None, str]:
        heatmap = compute_torch_gradcam(self._model, batch_tensor, class_index)
        if heatmap is not None:
            return heatmap, "gradcam"
        return (
            compute_occlusion_saliency(
                self.predict_batch, batch_tensor, class_index, baseline_prob
            ),
            "occlusion",
        )


def _find_weight_group(weights_root: object, layer_name: str) -> object | None:
    if layer_name not in weights_root:
        return None
    grp = weights_root[layer_name]
    if layer_name in grp:
        return grp[layer_name]
    return grp


def _read_tensor(group: object, prefix: str) -> np.ndarray:
    for candidate in (f"{prefix}:0", prefix):
        if candidate in group:
            return np.asarray(group[candidate], dtype=np.float32)
    raise KeyError(f"Missing weight '{prefix}' in HDF5 group")


def _build_torch_from_keras_h5(
    model_path: Path,
    h5py: object,
    torch: object,
    nn: object,
    default_size: tuple[int, int],
) -> tuple[object, tuple[int, int]]:
    """Reconstruct a Keras Sequential CNN (.h5) into an equivalent PyTorch nn.Module."""

    class _NHWCFlatten(nn.Module):
        def forward(self, x: object) -> object:
            # Match Keras channels_last Flatten order: (N, H, W, C)
            return x.permute(0, 2, 3, 1).contiguous().reshape(x.shape[0], -1)

    class _SequentialCNN(nn.Module):
        def __init__(self, ops: list[object], last_conv: object, has_softmax: bool) -> None:
            super().__init__()
            self.logits_net = nn.Sequential(*ops[:-1]) if has_softmax else nn.Sequential(*ops)
            self.tail = ops[-1] if has_softmax else None
            self.last_conv = last_conv

        def forward_logits(self, x: object) -> object:
            return self.logits_net(x)

        def forward(self, x: object) -> object:
            logits = self.logits_net(x)
            return self.tail(logits) if self.tail is not None else logits

    with h5py.File(str(model_path), "r") as fh:
        raw_cfg = fh.attrs.get("model_config")
        if raw_cfg is None:
            raise BackendUnavailableError("HDF5 file does not contain Keras model_config.")
        if isinstance(raw_cfg, bytes):
            raw_cfg = raw_cfg.decode("utf-8")
        model_cfg = json.loads(raw_cfg)
        if model_cfg.get("class_name") != "Sequential":
            raise BackendUnavailableError(
                f"TorchH5Backend supports Sequential .h5 models, got {model_cfg.get('class_name')}."
            )

        weights_root = fh["model_weights"]
        layers_cfg = model_cfg["config"]["layers"]
        input_size = default_size
        in_channels = 3
        ops: list[object] = []
        last_conv: object | None = None

        for layer in layers_cfg:
            cls = layer.get("class_name")
            lcfg = layer.get("config", {})
            lname = str(lcfg.get("name", ""))

            batch_shape = lcfg.get("batch_input_shape") or lcfg.get("batch_shape")
            if batch_shape and len(batch_shape) == 4 and batch_shape[1] and batch_shape[2]:
                input_size = (int(batch_shape[2]), int(batch_shape[1]))
                in_channels = int(batch_shape[3] or 3)

            if cls == "InputLayer":
                continue
            if cls == "Conv2D":
                grp = _find_weight_group(weights_root, lname)
                kernel = _read_tensor(grp, "kernel")  # (kH, kW, C_in, C_out)
                bias = _read_tensor(grp, "bias") if lcfg.get("use_bias", True) else None
                k_h, k_w, c_in, c_out = kernel.shape
                strides = tuple(int(s) for s in lcfg.get("strides", [1, 1]))
                padding = 0 if lcfg.get("padding", "valid") == "valid" else (k_h // 2, k_w // 2)
                conv = nn.Conv2d(
                    c_in,
                    c_out,
                    kernel_size=(k_h, k_w),
                    stride=strides,
                    padding=padding,
                    bias=bias is not None,
                )
                with torch.no_grad():
                    conv.weight.copy_(torch.from_numpy(np.transpose(kernel, (3, 2, 0, 1))))
                    if bias is not None and conv.bias is not None:
                        conv.bias.copy_(torch.from_numpy(bias))
                ops.append(conv)
                last_conv = conv
                in_channels = c_out
                if lcfg.get("activation") == "relu":
                    ops.append(nn.ReLU(inplace=False))
            elif cls == "MaxPooling2D":
                pool = tuple(int(p) for p in lcfg.get("pool_size", [2, 2]))
                strides = tuple(int(s) for s in lcfg.get("strides", pool))
                ops.append(nn.MaxPool2d(kernel_size=pool, stride=strides))
            elif cls == "Flatten":
                ops.append(_NHWCFlatten())
            elif cls == "GlobalAveragePooling2D":
                ops.append(nn.AdaptiveAvgPool2d((1, 1)))
                ops.append(_NHWCFlatten())
            elif cls == "Dense":
                grp = _find_weight_group(weights_root, lname)
                kernel = _read_tensor(grp, "kernel")  # (in_features, out_features)
                bias = _read_tensor(grp, "bias") if lcfg.get("use_bias", True) else None
                in_f, out_f = kernel.shape
                linear = nn.Linear(in_f, out_f, bias=bias is not None)
                with torch.no_grad():
                    linear.weight.copy_(torch.from_numpy(kernel.T.copy()))
                    if bias is not None and linear.bias is not None:
                        linear.bias.copy_(torch.from_numpy(bias))
                ops.append(linear)
                act = lcfg.get("activation")
                if act == "relu":
                    ops.append(nn.ReLU(inplace=False))
                elif act == "softmax":
                    ops.append(nn.Softmax(dim=-1))
            elif cls == "Dropout":
                ops.append(nn.Dropout(p=float(lcfg.get("rate", 0.5))))
            elif cls == "BatchNormalization":
                grp = _find_weight_group(weights_root, lname)
                gamma = _read_tensor(grp, "gamma")
                beta = _read_tensor(grp, "beta")
                mean = _read_tensor(grp, "moving_mean")
                var = _read_tensor(grp, "moving_variance")
                bn = nn.BatchNorm2d(in_channels, eps=float(lcfg.get("epsilon", 1e-3)))
                with torch.no_grad():
                    bn.weight.copy_(torch.from_numpy(gamma))
                    bn.bias.copy_(torch.from_numpy(beta))
                    bn.running_mean.copy_(torch.from_numpy(mean))
                    bn.running_var.copy_(torch.from_numpy(var))
                ops.append(bn)
            else:
                raise BackendUnavailableError(f"Unsupported Keras layer in TorchH5Backend: {cls}")

    has_softmax = bool(ops) and isinstance(ops[-1], nn.Softmax)
    return _SequentialCNN(ops, last_conv, has_softmax), input_size


class OnnxBackend:
    """Lightweight ONNX Runtime backend with batched occlusion explainability."""

    name = "onnxruntime"
    is_demo = False

    def __init__(self, model_path: Path, default_size: tuple[int, int] = (224, 224)) -> None:
        try:
            import onnxruntime as ort
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError(f"ONNX Runtime unavailable: {exc}") from exc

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
    """Deterministic image-derived heuristic simulator for UI/API testing without weights."""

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
    if (
        dest.exists()
        and not force
        and (not cfg.model.sha256 or sha256_file(dest) == cfg.model.sha256)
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
    """Select an active inference backend based on weights and working runtimes."""
    if demo:
        return DemoBackend(num_classes=cfg.model.num_classes, input_size=cfg.model.input_size)

    onnx_path = cfg.resolve_path(cfg.model.onnx_path)
    keras_path = cfg.resolve_path(cfg.model.path)
    errors: list[str] = []

    if keras_path.exists():
        for backend_cls in (KerasBackend, TorchH5Backend):
            try:
                return backend_cls(keras_path, default_size=cfg.model.input_size)
            except BackendUnavailableError as exc:
                errors.append(str(exc))

    if onnx_path.exists():
        try:
            return OnnxBackend(onnx_path, default_size=cfg.model.input_size)
        except BackendUnavailableError as exc:
            errors.append(str(exc))

    if errors:
        raise BackendUnavailableError(" | ".join(errors))

    raise ModelNotFoundError(
        f"No model found at {keras_path} or {onnx_path}. "
        "Run `plant-classifier download-model` or pass `--demo`."
    )
