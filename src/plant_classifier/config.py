"""Typed application configuration backed by config.json and environment overrides."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DOWNLOAD_URL = (
    "https://media.githubusercontent.com/media/Mukku27/Plant_Disease_Detection/"
    "main/App/Trained_model/Plant_Disease_Detection.h5"
)
DEFAULT_SHA256 = "1cf28041d59a6b78b1fa6c263a876388d9964ee2d83eed1147e6d83f7cd06718"


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing assets/class_indices.json."""
    candidates = [start] if start else []
    candidates.extend([Path.cwd(), Path(__file__).resolve().parents[2]])

    for base in candidates:
        for current in [base, *base.parents]:
            if (current / "assets" / "class_indices.json").exists():
                return current
    return Path.cwd()


@dataclass(slots=True)
class ModelConfig:
    path: Path = Path("model/Plant_Disease_Detection.h5")
    onnx_path: Path = Path("model/Plant_Disease_Detection.onnx")
    calibration_path: Path = Path("model/calibration.json")
    input_size: tuple[int, int] = (224, 224)
    num_classes: int = 38
    download_url: str = DEFAULT_DOWNLOAD_URL
    sha256: str = DEFAULT_SHA256


@dataclass(slots=True)
class PredictionConfig:
    confidence_threshold: float = 0.60
    margin_threshold: float = 0.15
    entropy_threshold: float = 0.55
    top_k: int = 5
    enable_gradcam: bool = True


@dataclass(slots=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    max_upload_mb: int = 15


@dataclass(slots=True)
class AppConfig:
    root_dir: Path = field(default_factory=find_project_root)
    model: ModelConfig = field(default_factory=ModelConfig)
    class_indices_path: Path = Path("assets/class_indices.json")
    disease_catalog_path: Path = Path("assets/disease_catalog.json")
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    def resolve_path(self, path: Path | str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (self.root_dir / p)


def _as_tuple_size(value: object) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    return (224, 224)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load configuration from config.json and apply PLANT_CLASSIFIER_* overrides."""
    root = find_project_root()
    cfg = AppConfig(root_dir=root)

    target = Path(config_path) if config_path else (root / "config.json")
    if target.exists():
        raw = json.loads(target.read_text(encoding="utf-8"))
        model_raw = raw.get("model", {})
        data_raw = raw.get("data", {})
        pred_raw = raw.get("prediction", {})
        srv_raw = raw.get("server", {})

        cfg.model = ModelConfig(
            path=Path(model_raw.get("path", cfg.model.path)),
            onnx_path=Path(model_raw.get("onnx_path", cfg.model.onnx_path)),
            calibration_path=Path(model_raw.get("calibration_path", cfg.model.calibration_path)),
            input_size=_as_tuple_size(model_raw.get("input_size", cfg.model.input_size)),
            num_classes=int(model_raw.get("num_classes", cfg.model.num_classes)),
            download_url=str(model_raw.get("download_url", cfg.model.download_url)),
            sha256=str(model_raw.get("sha256", cfg.model.sha256)),
        )
        cfg.class_indices_path = Path(data_raw.get("class_indices_path", cfg.class_indices_path))
        cfg.disease_catalog_path = Path(
            data_raw.get("disease_catalog_path", cfg.disease_catalog_path)
        )
        cfg.prediction = PredictionConfig(
            confidence_threshold=float(
                pred_raw.get("confidence_threshold", cfg.prediction.confidence_threshold)
            ),
            margin_threshold=float(
                pred_raw.get("margin_threshold", cfg.prediction.margin_threshold)
            ),
            entropy_threshold=float(
                pred_raw.get("entropy_threshold", cfg.prediction.entropy_threshold)
            ),
            top_k=int(pred_raw.get("top_k", cfg.prediction.top_k)),
            enable_gradcam=bool(pred_raw.get("enable_gradcam", cfg.prediction.enable_gradcam)),
        )
        cfg.server = ServerConfig(
            host=str(srv_raw.get("host", cfg.server.host)),
            port=int(srv_raw.get("port", cfg.server.port)),
            max_upload_mb=int(srv_raw.get("max_upload_mb", cfg.server.max_upload_mb)),
        )

    if env_model := os.getenv("PLANT_CLASSIFIER_MODEL"):
        cfg.model.path = Path(env_model)
    if env_classes := os.getenv("PLANT_CLASSIFIER_CLASSES"):
        cfg.class_indices_path = Path(env_classes)
    if env_thresh := os.getenv("PLANT_CLASSIFIER_CONFIDENCE_THRESHOLD"):
        cfg.prediction.confidence_threshold = float(env_thresh)

    return cfg
