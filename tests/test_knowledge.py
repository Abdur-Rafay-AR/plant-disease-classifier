"""Tests for 38-class label parsing and pathology knowledge base coverage."""

from __future__ import annotations

import json
from pathlib import Path

from plant_classifier.knowledge import KnowledgeBase, parse_class_label

ROOT = Path(__file__).resolve().parents[1]


def test_all_38_class_indices_have_catalog_entries() -> None:
    indices = json.loads((ROOT / "assets" / "class_indices.json").read_text(encoding="utf-8"))
    kb = KnowledgeBase(ROOT / "assets" / "disease_catalog.json")

    assert len(indices) == 38
    for idx in range(38):
        raw_class = indices[str(idx)]
        entry = kb.get(raw_class)
        assert entry.raw_class == raw_class
        assert entry.crop
        assert entry.condition
        assert entry.pathogen != "Not specified"
        assert len(entry.management) >= 1


def test_label_parsing_normalizes_spelling_and_parentheses() -> None:
    crop, cond, healthy = parse_class_label("Orange___Haunglongbing_(Citrus_greening)")
    assert crop == "Orange"
    assert cond == "Huanglongbing (Citrus Greening)"
    assert healthy is False

    crop_h, cond_h, is_h = parse_class_label("Tomato___healthy")
    assert crop_h == "Tomato"
    assert cond_h == "Healthy"
    assert is_h is True
