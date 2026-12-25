"""EXIF-aware, RGB-safe image preprocessing for plant leaf inference."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ImageSource = str | Path | bytes | BinaryIO | Image.Image


@dataclass(slots=True)
class PreprocessedImage:
    batch_tensor: np.ndarray  # shape (1, H, W, 3), dtype float32 in [0, 1]
    resized_rgb: Image.Image
    display_rgb: Image.Image
    original_width: int
    original_height: int
    original_format: str
    original_mode: str


class InvalidImageError(ValueError):
    """Raised when input bytes or files cannot be decoded as an image."""


def load_rgb_image(source: ImageSource) -> tuple[Image.Image, str, str]:
    """Decode an image source into an EXIF-normalized RGB PIL Image."""
    try:
        if isinstance(source, Image.Image):
            img = source.copy()
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            with Image.open(path) as opened:
                img = opened.copy()
                img.format = opened.format
        elif isinstance(source, (bytes, bytearray)):
            with Image.open(io.BytesIO(source)) as opened:
                img = opened.copy()
                img.format = opened.format
        else:
            with Image.open(source) as opened:
                img = opened.copy()
                img.format = opened.format
    except FileNotFoundError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Unable to decode image: {exc}") from exc

    original_format = img.format or "UNKNOWN"
    original_mode = img.mode

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        alpha = img.getchannel("A") if "A" in img.getbands() else None
        background.paste(img.convert("RGB"), mask=alpha)
        rgb = background
    elif img.mode != "RGB":
        rgb = img.convert("RGB")
    else:
        rgb = img

    return rgb, original_format, original_mode


def preprocess_image(
    source: ImageSource,
    target_size: tuple[int, int] = (224, 224),
    max_display_dim: int = 960,
) -> PreprocessedImage:
    """Load, convert to RGB, resize, and normalize into a float32 NHWC batch."""
    rgb, orig_fmt, orig_mode = load_rgb_image(source)
    orig_w, orig_h = rgb.size
    if max(orig_w, orig_h) > max_display_dim:
        display_rgb = rgb.copy()
        display_rgb.thumbnail((max_display_dim, max_display_dim), Image.Resampling.LANCZOS)
    else:
        display_rgb = rgb

    resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    batch = np.expand_dims(arr, axis=0)
    return PreprocessedImage(
        batch_tensor=batch,
        resized_rgb=resized,
        display_rgb=display_rgb,
        original_width=orig_w,
        original_height=orig_h,
        original_format=orig_fmt,
        original_mode=orig_mode,
    )
