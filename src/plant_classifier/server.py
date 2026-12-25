"""FastAPI server providing diagnostic inference, batch triage, and static SPA serving."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from plant_classifier import __version__
from plant_classifier.batch import summarize_results
from plant_classifier.config import AppConfig, load_config
from plant_classifier.predictor import PlantDiseasePredictor
from plant_classifier.preprocessing import InvalidImageError


def find_static_dir(cfg: AppConfig) -> Path | None:
    """Locate built frontend assets in package static/ or web/dist/."""
    pkg_static = Path(__file__).resolve().parent / "static"
    web_dist = cfg.root_dir / "web" / "dist"
    for candidate in (pkg_static, web_dist):
        if (candidate / "index.html").exists():
            return candidate
    return None


def create_app(
    config: AppConfig | None = None,
    predictor: PlantDiseasePredictor | None = None,
    demo: bool = False,
) -> FastAPI:
    cfg = config or load_config()
    active_predictor = predictor or PlantDiseasePredictor(config=cfg, demo=demo)
    max_bytes = cfg.server.max_upload_mb * 1024 * 1024

    app = FastAPI(
        title="Plant Disease Classifier API",
        version=__version__,
        description="Botanical pathology diagnostic API with Grad-CAM explainability.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "backend": active_predictor.backend.name,
            "is_demo": active_predictor.backend.is_demo,
            "is_calibrated": (
                active_predictor.calibration.calibrated and not active_predictor.backend.is_demo
            ),
            "temperature": active_predictor.calibration.temperature,
            "num_classes": len(active_predictor.idx_to_label),
            "input_size": list(active_predictor.backend.input_size),
            "thresholds": {
                "confidence": cfg.prediction.confidence_threshold,
                "margin": cfg.prediction.margin_threshold,
                "entropy": cfg.prediction.entropy_threshold,
            },
        }

    @app.get("/api/classes")
    def list_classes() -> dict[str, object]:
        entries = active_predictor.knowledge.list_all(active_predictor.class_names)
        crops = sorted({entry.crop for entry in entries})
        return {
            "total": len(entries),
            "crops": crops,
            "classes": [entry.to_dict() for entry in entries],
        }

    @app.post("/api/predict")
    async def predict_single(
        file: UploadFile = File(...),
        explain: bool = Query(default=True),
        top_k: int = Query(default=5, ge=1, le=38),
    ) -> JSONResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {cfg.server.max_upload_mb} MB limit.",
            )
        try:
            result = active_predictor.predict(
                raw,
                include_explainability=explain,
                top_k=top_k,
            )
        except InvalidImageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return JSONResponse({"filename": file.filename or "upload", **result.to_dict()})

    @app.post("/api/predict/batch")
    async def predict_batch(
        files: list[UploadFile] = File(...),
        explain: bool = Query(default=False),
    ) -> JSONResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded.")
        if len(files) > 50:
            raise HTTPException(status_code=400, detail="Maximum 50 files per batch request.")

        items: list[dict[str, object]] = []
        for upload in files:
            name = upload.filename or "unnamed"
            try:
                raw = await upload.read()
                if len(raw) > max_bytes:
                    raise ValueError(f"Exceeds {cfg.server.max_upload_mb} MB limit")
                res = active_predictor.predict(raw, include_explainability=explain)
                items.append({"filename": name, **res.to_dict()})
            except Exception as exc:
                items.append({"filename": name, "error": str(exc)})

        summary = summarize_results(items)
        return JSONResponse(summary.to_dict())

    static_dir = find_static_dir(cfg)
    if static_dir is not None:
        assets_subdir = static_dir / "assets"
        if assets_subdir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_subdir)), name="spa-assets")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(static_dir / "index.html")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            candidate = static_dir / full_path
            if candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(static_dir / "index.html")

    return app
