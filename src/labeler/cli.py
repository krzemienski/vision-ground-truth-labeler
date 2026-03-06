"""CLI entry point for vision ground truth labeler."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from .models import BatchConfig, LabelingReport
from .pipeline import (
    discover_frames,
    export_labels_csv,
    export_labels_json,
    run_pipeline,
)

console = Console()


@click.group()
@click.version_option(version="0.1.0")
def cli() -> None:
    """Vision ground truth labeler — classify video frames at scale."""


@cli.command()
@click.argument("frames_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--output", "-o", type=click.Path(path_type=Path), default=Path("labels.csv"))
@click.option("--batch-size", "-b", type=int, default=20, help="Frames per API call (max 100)")
@click.option("--model", "-m", default="claude-sonnet-4-20250514", help="Vision model to use")
@click.option("--fps", type=float, default=30.0, help="Video FPS for timestamp estimation")
@click.option("--format", "fmt", type=click.Choice(["csv", "json"]), default="csv")
@click.option("--dry-run", is_flag=True, help="Run without API calls")
@click.option("--max-retries", type=int, default=3, help="Max retries per batch")
def label(
    frames_dir: Path,
    output: Path,
    batch_size: int,
    model: str,
    fps: float,
    fmt: str,
    dry_run: bool,
    max_retries: int,
) -> None:
    """Label video frames using a vision model.

    FRAMES_DIR is the directory containing extracted video frames.
    """
    config = BatchConfig(
        batch_id=f"label-{frames_dir.name}",
        frames_dir=frames_dir,
        output_path=output,
        batch_size=min(batch_size, 100),
        max_retries=max_retries,
        model=model,
    )

    api_fn = None if dry_run else None  # Real API integration point
    report = run_pipeline(config, api_call_fn=api_fn, fps=fps)

    if fmt == "csv":
        export_labels_csv(report, output)
    else:
        export_labels_json(report, output.with_suffix(".json"))

    _print_report(report)


@cli.command()
@click.argument("frames_dir", type=click.Path(exists=True, path_type=Path))
def scan(frames_dir: Path) -> None:
    """Scan a directory and report frame statistics."""
    frames = discover_frames(frames_dir)
    console.print(f"\n[cyan]Found {len(frames)} frames in {frames_dir}[/cyan]\n")

    if frames:
        table = Table(title="Frame Summary")
        table.add_column("Property", style="bold")
        table.add_column("Value")
        table.add_row("Total frames", str(len(frames)))
        table.add_row("First frame", frames[0].name)
        table.add_row("Last frame", frames[-1].name)
        extensions = {f.suffix.lower() for f in frames}
        table.add_row("Formats", ", ".join(sorted(extensions)))
        total_bytes = sum(f.stat().st_size for f in frames)
        table.add_row("Total size", f"{total_bytes / (1024 * 1024):.1f} MB")
        table.add_row("Avg frame size", f"{total_bytes / len(frames) / 1024:.1f} KB")
        console.print(table)


@cli.command()
@click.argument("labels_file", type=click.Path(exists=True, path_type=Path))
def report(labels_file: Path) -> None:
    """Display a summary report from a labels file."""
    import csv
    import json

    if labels_file.suffix == ".json":
        data = json.loads(labels_file.read_text())
        labels = data.get("labels", [])
        console.print(f"\n[cyan]Loaded {len(labels)} labels from {labels_file}[/cyan]\n")

        dist: dict[str, int] = {}
        for lbl in labels:
            tt = lbl.get("transition_type", "unknown")
            dist[tt] = dist.get(tt, 0) + 1

        table = Table(title="Transition Distribution")
        table.add_column("Type", style="bold")
        table.add_column("Count", justify="right")
        table.add_column("Percentage", justify="right")
        for ttype, count in sorted(dist.items(), key=lambda x: x[1], reverse=True):
            pct = count / len(labels) * 100 if labels else 0
            table.add_row(ttype, str(count), f"{pct:.1f}%")
        console.print(table)
    else:
        with open(labels_file) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        console.print(f"\n[cyan]Loaded {len(rows)} labels from {labels_file}[/cyan]")


def _print_report(report: LabelingReport) -> None:
    """Print a summary table for a labeling report."""
    console.print()
    table = Table(title="Labeling Report")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Total frames", str(report.total_frames))
    table.add_row("Labeled", str(report.total_labeled))
    table.add_row("Errors", str(report.total_errors))
    table.add_row("Success rate", f"{report.overall_success_rate:.1%}")
    table.add_row("Batches", str(len(report.batches)))

    dist = report.transition_distribution()
    if dist:
        table.add_row("---", "---")
        for ttype, count in dist.items():
            table.add_row(f"  {ttype}", str(count))

    console.print(table)


if __name__ == "__main__":
    cli()
