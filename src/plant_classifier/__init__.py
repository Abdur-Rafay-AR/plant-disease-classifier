"""Plant Disease Classifier core package."""

from plant_classifier.config import AppConfig, load_config
from plant_classifier.predictor import PlantDiseasePredictor, PredictionResult

__all__ = [
    "AppConfig",
    "PlantDiseasePredictor",
    "PredictionResult",
    "load_config",
]
__version__ = "2.0.0"
