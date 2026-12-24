"""FastAPI integration tests using TestClient in demo mode."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from plant_classifier.cli import app as cli_app
from plant_classifier.config import load_config
from plant_classifier.server import create_app


def _make_rgba_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (96, 96), (34, 150, 62, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_classes_endpoints() -> None:
    app = create_app(config=load_config(), demo=True)
    client = TestClient(app)

    root = client.get("/")
    assert root.status_code == 200
    assert "Plant Disease Classifier" in root.text

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["num_classes"] == 38
    assert body["is_demo"] is True

    classes = client.get("/api/classes")
    assert classes.status_code == 200
    assert classes.json()["total"] == 38


def test_predict_single_accepts_rgba_png_and_rejects_corrupt() -> None:
    app = create_app(config=load_config(), demo=True)
    client = TestClient(app)

    resp = client.post(
        "/api/predict?explain=true&top_k=5",
        files={"file": ("leaf.png", _make_rgba_png(), "image/png")},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["filename"] == "leaf.png"
    assert len(payload["top_predictions"]) == 5
    assert payload["explainability"]["overlay_data_url"].startswith("data:image/png;base64,")

    bad = client.post(
        "/api/predict",
        files={"file": ("broken.jpg", b"invalid", "image/jpeg")},
    )
    assert bad.status_code == 422


def test_predict_batch_endpoint() -> None:
    app = create_app(config=load_config(), demo=True)
    client = TestClient(app)

    resp = client.post(
        "/api/predict/batch",
        files=[
            ("files", ("one.png", _make_rgba_png(), "image/png")),
            ("files", ("bad.jpg", b"oops", "image/jpeg")),
        ],
    )
    assert resp.status_code == 200
    summary = resp.json()
    assert summary["total_images"] == 2
    assert summary["successful"] == 1
    assert summary["failed"] == 1


def test_cli_doctor_and_classes() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["classes", "--crop", "Tomato"])
    assert res.exit_code == 0
    assert "Tomato" in res.output

    doc = runner.invoke(cli_app, ["doctor"])
    assert doc.exit_code == 0
    assert "Plant Disease Classifier" in doc.output
