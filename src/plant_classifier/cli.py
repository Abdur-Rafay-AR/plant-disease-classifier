"""Rich/Typer CLI for Plant Disease Classifier."""

from __future__ import annotations

import importlib.util
import json
import webbrowser
from pathlib import Path

import typer
import uvicorn
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from plant_classifier import __version__
from plant_classifier.backends import (
    BackendUnavailableError,
    ModelNotFoundError,
    download_model,
    sha256_file,
)
from plant_classifier.batch import run_batch_folder
from plant_classifier.config import load_config
from plant_classifier.knowledge import KnowledgeBase
from plant_classifier.predictor import PlantDiseasePredictor
from plant_classifier.server import create_app, find_static_dir

app = typer.Typer(
    name="plant-classifier",
    help="Botanical pathology diagnostic CLI, batch triage runner, and web workbench.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    demo: bool = typer.Option(False, "--demo", help="Run with simulated demo backend."),
    open_browser: bool = typer.Option(False, "--open", help="Open web UI in browser."),
) -> None:
    """Launch the FastAPI diagnostic server and React workbench."""
    cfg = load_config()
    try:
        fastapi_app = create_app(config=cfg, demo=demo)
    except (ModelNotFoundError, BackendUnavailableError) as exc:
        console.print(f"[bold red]Startup error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    url = f"http://{host}:{port}"
    mode_note = "[yellow]DEMO SIMULATOR[/yellow]" if demo else "[green]LIVE MODEL[/green]"
    console.print(
        Panel.fit(
            f"[bold]Plant Disease Classifier v{__version__}[/bold]\n"
            f"Mode: {mode_note}\n"
            f"URL:  [cyan]{url}[/cyan]",
            border_style="green" if not demo else "yellow",
        )
    )
    if open_browser:
        webbrowser.open(url)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command()
def predict(
    image_path: Path = typer.Argument(..., exists=True, help="Path to leaf image."),
    demo: bool = typer.Option(False, "--demo", help="Use simulated demo backend."),
    top_k: int = typer.Option(5, "--top-k", "-k", min=1, max=38, help="Top candidates to show."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
    no_explain: bool = typer.Option(False, "--no-explain", help="Skip Grad-CAM/saliency."),
) -> None:
    """Diagnose a single leaf image."""
    cfg = load_config()
    try:
        predictor = PlantDiseasePredictor(config=cfg, demo=demo)
        result = predictor.predict(
            image_path,
            include_explainability=not no_explain,
            top_k=top_k,
        )
    except (ModelNotFoundError, BackendUnavailableError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_out:
        console.print_json(json.dumps(result.to_dict()))
        return

    status = (
        "[bold green]HEALTHY[/bold green]"
        if result.knowledge.is_healthy
        else "[bold red]DISEASE DETECTED[/bold red]"
    )
    cal_note = (
        f"Calibrated (T={result.temperature:.2f})"
        if result.is_calibrated
        else "[yellow]Uncalibrated upstream weights[/yellow]"
    )
    score_label = "Confidence" if result.is_calibrated else "Softmax Score"
    console.print(
        Panel(
            f"{status}\n"
            f"[bold]Diagnosis:[/bold] {result.knowledge.display_name}\n"
            f"[bold]Pathogen:[/bold]  {result.knowledge.pathogen} "
            f"({result.knowledge.pathogen_type})\n"
            f"[bold]{score_label}:[/bold] {result.confidence * 100:.2f}%  |  "
            f"[bold]Margin:[/bold] {result.margin * 100:.1f}%  |  "
            f"[bold]Latency:[/bold] {result.latency_ms:.1f} ms\n"
            f"[bold]Backend:[/bold]   {result.backend_name} ({cal_note})",
            title="Diagnostic Summary",
            border_style="green" if result.knowledge.is_healthy else "red",
        )
    )
    if result.is_uncertain and result.uncertainty_reason:
        console.print(f"[yellow]{result.uncertainty_reason}[/yellow]")

    table = Table(title=f"Top {len(result.top_predictions)} Candidates", box=box.ROUNDED)
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Crop")
    table.add_column("Condition")
    table.add_column("Confidence", justify="right")
    for idx, cand in enumerate(result.top_predictions, start=1):
        table.add_row(str(idx), cand.crop, cand.condition, f"{cand.probability * 100:.2f}%")
    console.print(table)


@app.command()
def batch(
    folder: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of leaf images."),
    output: Path = typer.Option(Path("batch_results"), "--output", "-o", help="Report directory."),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Scan subdirectories."),
    demo: bool = typer.Option(False, "--demo", help="Use simulated demo backend."),
) -> None:
    """Run batch triage across a folder and generate JSON/CSV/Markdown reports."""
    cfg = load_config()
    try:
        predictor = PlantDiseasePredictor(config=cfg, demo=demo)
    except (ModelNotFoundError, BackendUnavailableError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    summary = run_batch_folder(predictor, folder, output, recursive=recursive)
    console.print(
        Panel.fit(
            f"Processed [bold]{summary.total_images}[/bold] images "
            f"([green]{summary.healthy_count} healthy[/green], "
            f"[red]{summary.diseased_count} diseased[/red], "
            f"[yellow]{summary.uncertain_count} uncertain[/yellow], "
            f"{summary.failed} failed)\n"
            f"Reports written to [cyan]{output}[/cyan]",
            title="Batch Triage Complete",
        )
    )


@app.command("download-model")
def cmd_download_model(
    force: bool = typer.Option(False, "--force", help="Re-download even if file exists."),
) -> None:
    """Download and SHA-256 verify the default 38-class PlantVillage model."""
    cfg = load_config()
    console.print("Downloading pretrained weights...")
    path = download_model(cfg, force=force)
    size_mb = path.stat().st_size / (1024 * 1024)
    console.print(f"[green]Verified model saved to {path} ({size_mb:.1f} MB)[/green]")


@app.command()
def train(
    data_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Dataset directory."),
    backbone: str = typer.Option(
        "mobilenet_v2", "--backbone", help="mobilenet_v2 or efficientnet_b0"
    ),
    warmup_epochs: int = typer.Option(8, "--warmup-epochs"),
    finetune_epochs: int = typer.Option(12, "--finetune-epochs"),
) -> None:
    """Train a transfer-learning classifier with proper train/val separation."""
    from plant_classifier.train import TrainConfig, train_transfer_model

    cfg = load_config()
    tcfg = TrainConfig(
        data_dir=data_dir,
        output_dir=cfg.resolve_path("model"),
        assets_dir=cfg.resolve_path("assets"),
        backbone=backbone,
        img_size=cfg.model.input_size,
        warmup_epochs=warmup_epochs,
        finetune_epochs=finetune_epochs,
    )
    metrics = train_transfer_model(tcfg)
    console.print_json(json.dumps(metrics))


@app.command()
def classes(
    crop: str | None = typer.Option(None, "--crop", "-c", help="Filter by crop name."),
) -> None:
    """Display all 38 supported crop/disease classes and pathogen metadata."""
    cfg = load_config()
    indices = json.loads(cfg.resolve_path(cfg.class_indices_path).read_text(encoding="utf-8"))
    kb = KnowledgeBase(cfg.resolve_path(cfg.disease_catalog_path))

    table = Table(title="Supported Plant Pathology Classes", box=box.ROUNDED)
    table.add_column("ID", justify="right", style="dim")
    table.add_column("Crop")
    table.add_column("Condition")
    table.add_column("Pathogen")
    table.add_column("Type")
    table.add_column("Severity")

    for idx_str in sorted(indices, key=lambda k: int(k)):
        entry = kb.get(indices[idx_str])
        if crop and crop.lower() not in entry.crop.lower():
            continue
        table.add_row(
            idx_str,
            entry.crop,
            entry.condition,
            entry.pathogen,
            entry.pathogen_type,
            entry.severity,
        )
    console.print(table)


@app.command()
def doctor() -> None:
    """Verify environment runtimes, model weights, SHA-256, and UI bundle."""
    cfg = load_config()
    model_path = cfg.resolve_path(cfg.model.path)
    onnx_path = cfg.resolve_path(cfg.model.onnx_path)
    classes_path = cfg.resolve_path(cfg.class_indices_path)
    catalog_path = cfg.resolve_path(cfg.disease_catalog_path)
    static_dir = find_static_dir(cfg)

    tf_spec = importlib.util.find_spec("tensorflow") is not None
    tf_ok = False
    tf_note = "Not installed (optional if torch+h5py installed)"
    if tf_spec:
        try:
            import tensorflow  # noqa: F401

            tf_ok = True
            tf_note = "Ready for .h5/.keras inference"
        except (ImportError, OSError) as exc:
            tf_note = f"Installed but blocked/broken: {exc}"

    torch_ok = (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("h5py") is not None
    )
    ort_ok = importlib.util.find_spec("onnxruntime") is not None
    model_ok = model_path.exists()
    sha_ok = model_ok and (not cfg.model.sha256 or sha256_file(model_path) == cfg.model.sha256)

    table = Table(title=f"Plant Disease Classifier v{__version__} Diagnostics", box=box.ROUNDED)
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")

    model_status = (
        "[green]OK[/green]"
        if sha_ok
        else ("[yellow]HASH MISMATCH[/yellow]" if model_ok else "[red]MISSING[/red]")
    )
    table.add_row(
        "TensorFlow runtime",
        "[green]OK[/green]" if tf_ok else "[yellow]UNAVAILABLE[/yellow]",
        tf_note,
    )
    table.add_row(
        "PyTorch + h5py runtime",
        "[green]OK[/green]" if torch_ok else "[yellow]MISSING[/yellow]",
        "Loads Sequential .h5 weights + Grad-CAM without TF",
    )
    table.add_row(
        "ONNX Runtime",
        "[green]OK[/green]" if ort_ok else "[yellow]MISSING[/yellow]",
        "Optional lightweight CPU inference",
    )
    cal_path = cfg.resolve_path(cfg.model.calibration_path)
    cal_exists = cal_path.exists()
    table.add_row("Keras model (.h5)", model_status, str(model_path))
    table.add_row(
        "Calibration profile",
        "[green]CALIBRATED[/green]" if cal_exists else "[yellow]UNCALIBRATED[/yellow]",
        str(cal_path) if cal_exists else "T=1.0 (uncalibrated PlantVillage weights)",
    )
    table.add_row(
        "ONNX model",
        "[green]OK[/green]" if onnx_path.exists() else "[dim]Not present[/dim]",
        str(onnx_path),
    )
    table.add_row(
        "Class indices",
        "[green]OK[/green]" if classes_path.exists() else "[red]MISSING[/red]",
        str(classes_path),
    )
    table.add_row(
        "Pathology catalog",
        "[green]OK[/green]" if catalog_path.exists() else "[red]MISSING[/red]",
        str(catalog_path),
    )
    table.add_row(
        "Web UI bundle",
        "[green]OK[/green]" if static_dir else "[yellow]NOT BUILT[/yellow]",
        str(static_dir or "Run npm run build in web/"),
    )

    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
