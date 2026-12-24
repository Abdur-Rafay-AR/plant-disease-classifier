"""Batch image triage processor and JSON/CSV/Markdown report generator."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from plant_classifier.predictor import PlantDiseasePredictor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(slots=True)
class BatchSummary:
    total_images: int
    successful: int
    failed: int
    healthy_count: int
    diseased_count: int
    uncertain_count: int
    average_confidence_pct: float
    crop_counts: dict[str, int]
    condition_counts: dict[str, int]
    items: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_images": self.total_images,
            "successful": self.successful,
            "failed": self.failed,
            "healthy_count": self.healthy_count,
            "diseased_count": self.diseased_count,
            "uncertain_count": self.uncertain_count,
            "average_confidence_pct": round(self.average_confidence_pct, 2),
            "crop_counts": self.crop_counts,
            "condition_counts": self.condition_counts,
            "items": self.items,
        }


def collect_image_files(folder: Path, recursive: bool = False) -> list[Path]:
    """Return sorted unique image files in folder (case-insensitive safe on Windows)."""
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda p: str(p).lower())


def summarize_results(items: list[dict[str, object]]) -> BatchSummary:
    valid = [item for item in items if "error" not in item]
    failed = len(items) - len(valid)
    healthy = sum(1 for item in valid if item.get("is_healthy"))
    uncertain = sum(1 for item in valid if item.get("is_uncertain"))
    diseased = len(valid) - healthy

    crop_counts: dict[str, int] = {}
    condition_counts: dict[str, int] = {}
    conf_sum = 0.0

    for item in valid:
        crop = str(item.get("crop", "Unknown"))
        condition = str(item.get("display_name", item.get("raw_class", "Unknown")))
        crop_counts[crop] = crop_counts.get(crop, 0) + 1
        condition_counts[condition] = condition_counts.get(condition, 0) + 1
        conf_sum += float(item.get("confidence_pct", 0.0))

    avg_conf = (conf_sum / len(valid)) if valid else 0.0
    return BatchSummary(
        total_images=len(items),
        successful=len(valid),
        failed=failed,
        healthy_count=healthy,
        diseased_count=diseased,
        uncertain_count=uncertain,
        average_confidence_pct=avg_conf,
        crop_counts=dict(sorted(crop_counts.items())),
        condition_counts=dict(
            sorted(condition_counts.items(), key=lambda pair: pair[1], reverse=True)
        ),
        items=items,
    )


def run_batch_folder(
    predictor: PlantDiseasePredictor,
    folder: Path,
    output_dir: Path | None = None,
    *,
    recursive: bool = False,
    include_explainability: bool = False,
) -> BatchSummary:
    """Predict all images in a folder and optionally write JSON/CSV/Markdown reports."""
    image_files = collect_image_files(folder, recursive=recursive)
    items: list[dict[str, object]] = []

    for img_path in image_files:
        try:
            res = predictor.predict(img_path, include_explainability=include_explainability)
            items.append(
                {
                    "filename": img_path.name,
                    "filepath": str(img_path),
                    **res.to_dict(),
                }
            )
        except Exception as exc:
            items.append(
                {
                    "filename": img_path.name,
                    "filepath": str(img_path),
                    "error": str(exc),
                }
            )

    summary = summarize_results(items)
    if output_dir is not None:
        write_batch_reports(summary, output_dir)
    return summary


def write_batch_reports(summary: BatchSummary, output_dir: Path) -> dict[str, Path]:
    """Write JSON, CSV, and Markdown triage reports into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = output_dir / f"predictions_{stamp}.json"
    json_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    csv_path = output_dir / f"predictions_{stamp}.csv"
    valid_items = [item for item in summary.items if "error" not in item]
    fieldnames = [
        "filename",
        "crop",
        "condition",
        "raw_class",
        "is_healthy",
        "confidence_pct",
        "margin",
        "normalized_entropy",
        "is_uncertain",
        "latency_ms",
        "top_2_class",
        "top_2_confidence_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in valid_items:
            top_preds = item.get("top_predictions", [])
            second = top_preds[1] if isinstance(top_preds, list) and len(top_preds) > 1 else {}
            writer.writerow(
                {
                    "filename": item.get("filename", ""),
                    "crop": item.get("crop", ""),
                    "condition": item.get("condition", ""),
                    "raw_class": item.get("raw_class", ""),
                    "is_healthy": item.get("is_healthy", ""),
                    "confidence_pct": item.get("confidence_pct", ""),
                    "margin": item.get("margin", ""),
                    "normalized_entropy": item.get("normalized_entropy", ""),
                    "is_uncertain": item.get("is_uncertain", ""),
                    "latency_ms": item.get("latency_ms", ""),
                    "top_2_class": second.get("raw_class", ""),
                    "top_2_confidence_pct": second.get("confidence_pct", ""),
                }
            )

    md_path = output_dir / f"summary_report_{stamp}.md"
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")

    return {"json": json_path, "csv": csv_path, "markdown": md_path}


def render_markdown_report(summary: BatchSummary) -> str:
    """Format a safe Markdown summary report (handles zero-valid batches cleanly)."""
    succ = summary.successful
    total = summary.total_images
    success_rate = (succ / total * 100.0) if total > 0 else 0.0
    healthy_pct = (summary.healthy_count / succ * 100.0) if succ > 0 else 0.0
    diseased_pct = (summary.diseased_count / succ * 100.0) if succ > 0 else 0.0

    lines = [
        "# Plant Disease Classification Batch Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary",
        f"- **Total Images:** {total}",
        f"- **Successful Predictions:** {succ} ({success_rate:.1f}%)",
        f"- **Failed Predictions:** {summary.failed}",
        f"- **Uncertain / Low Confidence:** {summary.uncertain_count}",
        f"- **Average Confidence:** {summary.average_confidence_pct:.1f}%",
        "",
        "## Health Distribution",
        f"- **Healthy:** {summary.healthy_count} ({healthy_pct:.1f}%)",
        f"- **Diseased:** {summary.diseased_count} ({diseased_pct:.1f}%)",
        "",
        "## Crop Breakdown",
    ]
    for crop, count in summary.crop_counts.items():
        pct = (count / succ * 100.0) if succ > 0 else 0.0
        lines.append(f"- **{crop}:** {count} ({pct:.1f}%)")

    lines.extend(["", "## Condition Breakdown"])
    for cond, count in summary.condition_counts.items():
        pct = (count / succ * 100.0) if succ > 0 else 0.0
        lines.append(f"- **{cond}:** {count} ({pct:.1f}%)")

    errors = [item for item in summary.items if "error" in item]
    if errors:
        lines.extend(["", "## Failed Files"])
        for err in errors:
            lines.append(f"- **{err.get('filename', 'unknown')}:** {err.get('error', '')}")

    return "\n".join(lines) + "\n"
