"""Visual explainability via Grad-CAM (Keras) and batched occlusion saliency."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable

import numpy as np
from PIL import Image


def _turbo_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map [0, 1] 2D float array to an RGB uint8 heatmap without matplotlib."""
    x = np.clip(heatmap, 0.0, 1.0)
    anchors_x = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    anchors_rgb = np.array(
        [
            [20, 35, 95],     # deep indigo
            [16, 150, 165],   # teal
            [115, 220, 90],   # botanical green
            [248, 196, 40],   # amber
            [225, 45, 35],    # alert crimson
        ],
        dtype=np.float32,
    )
    r = np.interp(x, anchors_x, anchors_rgb[:, 0])
    g = np.interp(x, anchors_x, anchors_rgb[:, 1])
    b = np.interp(x, anchors_x, anchors_rgb[:, 2])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def render_heatmap_overlay(
    display_rgb: Image.Image,
    heatmap_2d: np.ndarray,
    alpha: float = 0.62,
    activation_floor: float = 0.22,
) -> tuple[str, str]:
    """Blend a [0, 1] heatmap over display_rgb preserving aspect ratio and crisp background."""
    w, h = display_rgb.size
    hm_img = Image.fromarray(np.clip(heatmap_2d * 255.0, 0, 255).astype(np.uint8), mode="L")
    hm_bicubic = hm_img.resize((w, h), Image.Resampling.BICUBIC)
    hm_resized = np.asarray(hm_bicubic, dtype=np.float32) / 255.0

    # Zero out sub-threshold activations so non-lesion background stays uncolored
    salient = np.clip((hm_resized - activation_floor) / max(1e-5, 1.0 - activation_floor), 0.0, 1.0)
    salient = salient**1.15

    colored = _turbo_colormap(hm_resized)
    base_arr = np.asarray(display_rgb, dtype=np.float32)

    pixel_alpha = alpha * salient[..., None]
    blended = (1.0 - pixel_alpha) * base_arr + pixel_alpha * colored.astype(np.float32)
    overlay_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

    # Emit transparent RGBA heatmap for optional pure-layer compositing
    rgba_arr = np.zeros((h, w, 4), dtype=np.uint8)
    rgba_arr[:, :, :3] = colored
    rgba_arr[:, :, 3] = np.clip(salient * 220.0, 0, 255).astype(np.uint8)
    heatmap_img = Image.fromarray(rgba_arr, mode="RGBA")

    return _encode_png_data_url(overlay_img), _encode_png_data_url(heatmap_img)


def _encode_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def find_last_conv_layer_name(model: object) -> str | None:
    """Inspect a Keras model from output backwards to locate the last 4D spatial layer."""
    layers = getattr(model, "layers", [])
    for layer in reversed(layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None:
            output = getattr(layer, "output", None)
            output_shape = getattr(output, "shape", None)
        if output_shape is not None and len(output_shape) == 4:
            name = getattr(layer, "name", None)
            if name and "input" not in name.lower():
                return str(name)
    return None


def compute_keras_gradcam(
    model: object,
    batch_tensor: np.ndarray,
    class_index: int,
    layer_name: str | None = None,
) -> np.ndarray | None:
    """Compute Grad-CAM spatial importance map for a Keras model."""
    import tensorflow as tf

    target_layer = layer_name or find_last_conv_layer_name(model)
    if not target_layer:
        return None

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer).output, model.output],
    )
    inputs = tf.convert_to_tensor(batch_tensor, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(inputs, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def compute_torch_gradcam(
    model: object,
    batch_tensor: np.ndarray,
    class_index: int,
) -> np.ndarray | None:
    """Compute Grad-CAM spatial importance map for a PyTorch model."""
    import torch

    target_layer = getattr(model, "last_conv", None)
    if target_layer is None:
        return None

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod: object, _inp: object, out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(_mod: object, _grad_in: object, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        nchw = np.transpose(batch_tensor, (0, 3, 1, 2)).astype(np.float32)
        tensor = torch.from_numpy(nchw).requires_grad_(True)
        # Backprop from pre-softmax logits to avoid vanishing gradients at high confidence
        logits = (
            model.forward_logits(tensor)
            if hasattr(model, "forward_logits")
            else model(tensor)
        )
        score = logits[0, class_index]
        score.backward()

        if not activations or not gradients:
            return None

        act = activations[0][0].detach()
        grad = gradients[0][0].detach()
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))
        max_val = float(cam.max().item())
        if max_val > 0:
            cam = cam / max_val
        return cam.cpu().numpy().astype(np.float32)
    finally:
        h_fwd.remove()
        h_bwd.remove()


def compute_occlusion_saliency(
    predict_batch_fn: Callable[[np.ndarray], np.ndarray],
    batch_tensor: np.ndarray,
    class_index: int,
    baseline_prob: float,
    grid_size: int = 7,
) -> np.ndarray:
    """Batched occlusion sensitivity fallback for backends without gradients."""
    _, height, width, _ = batch_tensor.shape
    patch_h = max(1, height // grid_size)
    patch_w = max(1, width // grid_size)

    mean_color = batch_tensor[0].mean(axis=(0, 1), keepdims=True)
    occluded_batch = []
    coords: list[tuple[int, int]] = []

    for gy in range(grid_size):
        for gx in range(grid_size):
            y0, y1 = gy * patch_h, min(height, (gy + 1) * patch_h)
            x0, x1 = gx * patch_w, min(width, (gx + 1) * patch_w)
            masked = batch_tensor[0].copy()
            masked[y0:y1, x0:x1, :] = mean_color
            occluded_batch.append(masked)
            coords.append((gy, gx))

    probs = predict_batch_fn(np.stack(occluded_batch, axis=0))
    heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)
    for idx, (gy, gx) in enumerate(coords):
        drop = max(0.0, baseline_prob - float(probs[idx, class_index]))
        heatmap[gy, gx] = drop

    max_val = float(heatmap.max())
    if max_val > 0:
        heatmap /= max_val
    return heatmap
