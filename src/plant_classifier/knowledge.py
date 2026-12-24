"""Plant pathology label parsing and 38-class agronomic knowledge base."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DiseaseKnowledge:
    raw_class: str
    crop: str
    condition: str
    display_name: str
    is_healthy: bool
    pathogen: str
    pathogen_type: str
    severity: str
    symptoms: str
    management: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "raw_class": self.raw_class,
            "crop": self.crop,
            "condition": self.condition,
            "display_name": self.display_name,
            "is_healthy": self.is_healthy,
            "pathogen": self.pathogen,
            "pathogen_type": self.pathogen_type,
            "severity": self.severity,
            "symptoms": self.symptoms,
            "management": list(self.management),
        }


def parse_class_label(raw_class: str) -> tuple[str, str, bool]:
    """Parse a PlantVillage class identifier into (crop, condition, is_healthy)."""
    parts = raw_class.split("___", maxsplit=1)
    if len(parts) == 2:
        crop_raw, cond_raw = parts
    else:
        crop_raw, cond_raw = "Unknown", raw_class

    crop = _clean_segment(crop_raw)
    condition = _clean_segment(cond_raw)
    is_healthy = "healthy" in raw_class.lower()
    if is_healthy:
        condition = "Healthy"
    return crop, condition, is_healthy


def _clean_segment(text: str) -> str:
    cleaned = text.replace("_", " ").replace(" ,", ",").strip()
    cleaned = " ".join(cleaned.split())
    if cleaned.lower() == "haunglongbing (citrus greening)":
        return "Huanglongbing (Citrus Greening)"
    words = []
    for token in cleaned.split(" "):
        if token.startswith("(") and len(token) > 1:
            words.append(f"({token[1].upper()}{token[2:]}")
        elif token.lower() in {"and", "or", "of"} and words:
            words.append(token.lower())
        else:
            words.append(token[0].upper() + token[1:] if token else token)
    return " ".join(words)


class KnowledgeBase:
    """Lookup service mapping PlantVillage class names to pathology entries."""

    def __init__(self, catalog_path: Path | None = None) -> None:
        self._catalog: dict[str, dict[str, object]] = {}
        if catalog_path and catalog_path.exists():
            self._catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    def get(self, raw_class: str) -> DiseaseKnowledge:
        crop, condition, is_healthy = parse_class_label(raw_class)
        display_name = f"{crop} — {condition}"
        entry = self._catalog.get(raw_class, {})

        default_type = "Healthy" if is_healthy else "Unknown"
        default_severity = "None" if is_healthy else "Moderate"
        default_symptoms = (
            "No visible pathogen lesions detected."
            if is_healthy
            else "Visual foliar symptoms consistent with classified condition."
        )
        default_mgmt = (
            ["Continue routine crop scouting and balanced irrigation."]
            if is_healthy
            else ["Isolate affected foliage and verify with local agricultural extension."]
        )

        return DiseaseKnowledge(
            raw_class=raw_class,
            crop=crop,
            condition=condition,
            display_name=display_name,
            is_healthy=is_healthy,
            pathogen=str(entry.get("pathogen", "Not specified")),
            pathogen_type=str(entry.get("pathogen_type", default_type)),
            severity=str(entry.get("severity", default_severity)),
            symptoms=str(entry.get("symptoms", default_symptoms)),
            management=tuple(str(item) for item in entry.get("management", default_mgmt)),
        )

    def list_all(self, class_names: list[str]) -> list[DiseaseKnowledge]:
        return [self.get(name) for name in class_names]
