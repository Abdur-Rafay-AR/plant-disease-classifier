"""Tests for EXIF-aware, RGBA-safe image preprocessing."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from plant_classifier.preprocessing import InvalidImageError, preprocess_image


def _image_bytes(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_preprocess_rgba_png_bytes() -> None:
    rgba = Image.new("RGBA", (320, 240), (30, 180, 70, 128))
    raw = _image_bytes(rgba, "PNG")

    result = preprocess_image(raw, target_size=(224, 224))

    assert result.batch_tensor.shape == (1, 224, 224, 3)
    assert result.batch_tensor.dtype == np.float32
    assert 0.0 <= float(result.batch_tensor.min()) <= float(result.batch_tensor.max()) <= 1.0
    assert result.original_width == 320
    assert result.original_height == 240
    assert result.original_format == "PNG"
    assert result.original_mode == "RGBA"


def test_preprocess_palette_and_grayscale_images() -> None:
    palette_img = Image.new("P", (100, 100))
    gray_img = Image.new("L", (120, 80), 128)

    p_res = preprocess_image(palette_img, target_size=(128, 128))
    g_res = preprocess_image(gray_img, target_size=(128, 128))

    assert p_res.batch_tensor.shape == (1, 128, 128, 3)
    assert g_res.batch_tensor.shape == (1, 128, 128, 3)


def test_preprocess_corrupt_bytes_raises_invalid_image_error() -> None:
    with pytest.raises(InvalidImageError):
        preprocess_image(b"not-a-valid-image-payload")


def test_preprocess_missing_path_raises_file_not_found(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "missing.jpg")
