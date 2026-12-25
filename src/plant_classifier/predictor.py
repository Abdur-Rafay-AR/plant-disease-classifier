"""High-level plant disease diagnostic predictor with uncertainty and Grad-CAM."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np

from plant_classifier.backends import InferenceBackend, create_backend
from plant_classifier.calibration import (
    CalibrationProfile,
    load_calibration,
    scale_probabilities,
    softmax_with_temperature,
)
from plant_classifier.config import AppConfig, load_config
from plant_classifier.gradcam import render_heatmap_overlay
from plant_classifier.knowledge import DiseaseKnowledge, KnowledgeBase
from plant_classifier.preprocessing import ImageSource, preprocess_image


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    raw_class: str
    crop: str
    condition: str
    display_name: str
    probability: float
    is_healthy: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_class": self.raw_class,
            "crop": self.crop,
            "condition": self.condition,
            "display_name": self.display_name,
            "probability": round(self.probability, 6),
            "confidence_pct": round(self.probability * 100.0, 2),
            "is_healthy": self.is_healthy,
        }


@dataclass(slots=True)
class PredictionResult:
    raw_class: str
    knowledge: DiseaseKnowledge
    confidence: float
    margin: float
    normalized_entropy: float
    is_uncertain: bool
    uncertainty_reason: str | None
    top_predictions: list[RankedCandidate]
    latency_ms: float
    backend_name: str
    is_demo: bool
    is_calibrated: bool
    temperature: float
    image_width: int
    image_height: int
    image_format: str
    image_mode: str
    explainability_method: str | None = None
    overlay_data_url: str | None = None
    heatmap_data_url: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_class": self.raw_class,
            "crop": self.knowledge.crop,
            "condition": self.knowledge.condition,
            "display_name": self.knowledge.display_name,
            "is_healthy": self.knowledge.is_healthy,
            "confidence": round(self.confidence, 6),
            "confidence_pct": round(self.confidence * 100.0, 2),
            "margin": round(self.margin, 6),
            "normalized_entropy": round(self.normalized_entropy, 6),
            "is_uncertain": self.is_uncertain,
            "uncertainty_reason": self.uncertainty_reason,
            "pathology": self.knowledge.to_dict(),
            "top_predictions": [item.to_dict() for item in self.top_predictions],
            "latency_ms": round(self.latency_ms, 2),
            "backend": self.backend_name,
            "is_demo": self.is_demo,
            "is_calibrated": self.is_calibrated,
            "temperature": round(self.temperature, 4),
            "image": {
                "width": self.image_width,
                "height": self.image_height,
                "format": self.image_format,
                "mode": self.image_mode,
            },
            "explainability": {
                "method": self.explainability_method,
                "overlay_data_url": self.overlay_data_url,
                "heatmap_data_url": self.heatmap_data_url,
            },
        }


class PlantDiseasePredictor:
    """Orchestrates preprocessing, inference, uncertainty scoring, and explainability."""

    def __init__(
        self,
        config: AppConfig | None = None,
        backend: InferenceBackend | None = None,
        calibration: CalibrationProfile | None = None,
        demo: bool = False,
    ) -> None:
        self.config = config or load_config()
        self.backend = backend or create_backend(self.config, demo=demo)
        self.calibration = calibration or (
            CalibrationProfile(calibrated=False, temperature=1.0, source="demo")
            if self.backend.is_demo
            else load_calibration(self.config.resolve_path(self.config.model.calibration_path))
        )
        self.idx_to_label = self._load_class_indices()
        self.knowledge = KnowledgeBase(
            self.config.resolve_path(self.config.disease_catalog_path)
        )

    def _load_class_indices(self) -> dict[int, str]:
        path = self.config.resolve_path(self.config.class_indices_path)
        if not path.exists():
            raise FileNotFoundError(f"Class indices file not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): str(v) for k, v in raw.items()}

    @property
    def class_names(self) -> list[str]:
        return [self.idx_to_label[idx] for idx in sorted(self.idx_to_label)]

    def predict(
        self,
        source: ImageSource,
        *,
        include_explainability: bool | None = None,
        top_k: int | None = None,
    ) -> PredictionResult:
        started = time.perf_counter()
        target_size = self.backend.input_size or self.config.model.input_size
        prep = preprocess_image(source, target_size=target_size)

        if self.calibration.calibrated and not self.backend.is_demo:
            logits_fn = getattr(self.backend, "predict_logits_batch", None)
            if callable(logits_fn):
                raw_logits = logits_fn(prep.batch_tensor)[0]
                probs = softmax_with_temperature(raw_logits, self.calibration.temperature)
            else:
                raw_probs = self.backend.predict_batch(prep.batch_tensor)[0]
                probs = scale_probabilities(raw_probs, self.calibration.temperature)
        else:
            probs = self.backend.predict_batch(prep.batch_tensor)[0]
        k = max(1, min(top_k or self.config.prediction.top_k, len(probs)))

        sorted_indices = np.argsort(probs)[::-1]
        best_idx = int(sorted_indices[0])
        second_idx = int(sorted_indices[1]) if len(sorted_indices) > 1 else best_idx

        best_prob = float(probs[best_idx])
        second_prob = float(probs[second_idx]) if len(sorted_indices) > 1 else 0.0
        margin = max(0.0, best_prob - second_prob)
        norm_entropy = _normalized_entropy(probs)

        is_calibrated = self.calibration.calibrated and not self.backend.is_demo
        is_uncertain, reason = self._assess_uncertainty(
            best_prob, margin, norm_entropy, is_calibrated=is_calibrated
        )

        top_candidates: list[RankedCandidate] = []
        for idx_np in sorted_indices[:k]:
            idx = int(idx_np)
            raw_name = self.idx_to_label.get(idx, f"Class_{idx}")
            info = self.knowledge.get(raw_name)
            top_candidates.append(
                RankedCandidate(
                    raw_class=raw_name,
                    crop=info.crop,
                    condition=info.condition,
                    display_name=info.display_name,
                    probability=float(probs[idx]),
                    is_healthy=info.is_healthy,
                )
            )

        best_class = self.idx_to_label.get(best_idx, f"Class_{best_idx}")
        knowledge = self.knowledge.get(best_class)

        want_explain = (
            self.config.prediction.enable_gradcam
            if include_explainability is None
            else include_explainability
        )
        explain_method: str | None = None
        overlay_url: str | None = None
        heatmap_url: str | None = None
        if want_explain:
            heatmap, explain_method = self.backend.explain(
                prep.batch_tensor, best_idx, best_prob
            )
            if heatmap is not None:
                overlay_url, heatmap_url = render_heatmap_overlay(prep.display_rgb, heatmap)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return PredictionResult(
            raw_class=best_class,
            knowledge=knowledge,
            confidence=best_prob,
            margin=margin,
            normalized_entropy=norm_entropy,
            is_uncertain=is_uncertain,
            uncertainty_reason=reason,
            top_predictions=top_candidates,
            latency_ms=elapsed_ms,
            backend_name=self.backend.name,
            is_demo=self.backend.is_demo,
            is_calibrated=is_calibrated,
            temperature=self.calibration.temperature if not self.backend.is_demo else 1.0,
            image_width=prep.original_width,
            image_height=prep.original_height,
            image_format=prep.original_format,
            image_mode=prep.original_mode,
            explainability_method=explain_method,
            overlay_data_url=overlay_url,
            heatmap_data_url=heatmap_url,
        )

    def _assess_uncertainty(
        self,
        confidence: float,
        margin: float,
        norm_entropy: float,
        *,
        is_calibrated: bool,
    ) -> tuple[bool, str | None]:
        pred_cfg = self.config.prediction
        reasons: list[str] = []
        if confidence < pred_cfg.confidence_threshold:
            reasons.append(
                f"confidence {confidence:.1%} is below {pred_cfg.confidence_threshold:.0%}"
            )
        if margin < pred_cfg.margin_threshold:
            reasons.append(f"top-2 margin {margin:.1%} is narrow")
        if norm_entropy > pred_cfg.entropy_threshold:
            reasons.append(f"normalized entropy {norm_entropy:.2f} indicates diffuse probabilities")

        if not is_calibrated and not self.backend.is_demo:
            base = (
                "Uncalibrated weights: raw softmax/entropy cannot verify certainty without a "
                "validation calibration profile (model/calibration.json)."
            )
            if reasons:
                return True, base + " Additionally, " + "; ".join(reasons) + "."
            return True, base

        if reasons:
            return (
                True,
                "Low certainty: "
                + "; ".join(reasons)
                + ". Retake a closer, well-lit leaf photo.",
            )
        return False, None


def _normalized_entropy(probs: np.ndarray) -> float:
    n = len(probs)
    if n <= 1:
        return 0.0
    safe = np.clip(probs, 1e-12, 1.0)
    entropy = float(-np.sum(safe * np.log(safe)))
    return min(1.0, max(0.0, entropy / math.log(n)))
