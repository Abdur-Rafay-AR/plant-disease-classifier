"""Post-hoc temperature scaling calibration and NLL evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    calibrated: bool = False
    temperature: float = 1.0
    nll_before: float | None = None
    nll_after: float | None = None
    source: str = "uncalibrated"

    def to_dict(self) -> dict[str, object]:
        return {
            "calibrated": self.calibrated,
            "temperature": round(self.temperature, 4),
            "nll_before": round(self.nll_before, 6) if self.nll_before is not None else None,
            "nll_after": round(self.nll_after, 6) if self.nll_after is not None else None,
            "source": self.source,
        }


def load_calibration(path: Path) -> CalibrationProfile:
    """Load calibration profile if present; otherwise return uncalibrated default (T=1.0)."""
    if not path.exists():
        return CalibrationProfile()
    raw = json.loads(path.read_text(encoding="utf-8"))
    temp = float(raw.get("temperature", 1.0))
    if temp <= 0.0:
        raise ValueError(f"Calibration temperature must be positive, got {temp}")
    return CalibrationProfile(
        calibrated=bool(raw.get("calibrated", False)),
        temperature=temp,
        nll_before=raw.get("nll_before"),
        nll_after=raw.get("nll_after"),
        source=str(raw.get("source", "calibration.json")),
    )


def save_calibration(profile: CalibrationProfile, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    return path


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute temperature-scaled softmax probabilities over pre-softmax logits."""
    scaled = logits.astype(np.float64) / max(float(temperature), 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def scale_probabilities(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling cleanly to probabilities via log-odds equivalence."""
    if abs(temperature - 1.0) < 1e-6:
        return probs.astype(np.float32)
    log_probs = np.log(np.clip(probs.astype(np.float64), 1e-12, 1.0))
    return softmax_with_temperature(log_probs, temperature=temperature)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Mean negative log-likelihood for integer class labels or one-hot targets."""
    probs = softmax_with_temperature(logits, temperature=temperature)
    idx = np.argmax(labels, axis=-1) if labels.ndim > 1 else labels.astype(np.int64)
    chosen = np.clip(probs[np.arange(len(idx)), idx], 1e-12, 1.0)
    return float(-np.mean(np.log(chosen)))


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    min_temp: float = 0.25,
    max_temp: float = 10.0,
) -> tuple[float, float, float]:
    """Fit a scalar temperature minimizing NLL via coarse grid + golden-section refinement."""
    nll_before = compute_nll(logits, labels, temperature=1.0)
    grid = np.linspace(min_temp, max_temp, 160)
    best_t = float(min(grid, key=lambda t: compute_nll(logits, labels, float(t))))

    # Local golden-section refinement around grid optimum
    step = (max_temp - min_temp) / 159.0
    lo = max(min_temp, best_t - step)
    hi = min(max_temp, best_t + step)
    phi = (5.0**0.5 - 1.0) / 2.0

    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = compute_nll(logits, labels, c)
    fd = compute_nll(logits, labels, d)
    for _ in range(30):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = compute_nll(logits, labels, c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = compute_nll(logits, labels, d)

    fitted_t = (lo + hi) / 2.0
    nll_after = compute_nll(logits, labels, fitted_t)
    if nll_before <= nll_after:
        return 1.0, nll_before, nll_before
    return float(fitted_t), nll_before, nll_after
