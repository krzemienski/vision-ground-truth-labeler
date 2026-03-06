"""Core labeling pipeline: batch frames, send to vision model, collect labels."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .models import (
    BatchConfig,
    BatchResult,
    Confidence,
    FrameLabel,
    LabelingReport,
    TransitionType,
)
from .prompt_builder import build_classification_prompt

console = Console()

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def discover_frames(frames_dir: Path) -> list[Path]:
    """Find all image frames in a directory, sorted by name."""
    frames = [
        f
        for f in sorted(frames_dir.iterdir())
        if f.suffix.lower() in SUPPORTED_EXTENSIONS and f.is_file()
    ]
    return frames


def encode_frame_base64(frame_path: Path) -> str:
    """Read a frame file and return its base64 encoding."""
    raw = frame_path.read_bytes()
    return base64.b64encode(raw).decode("utf-8")


def media_type_for(frame_path: Path) -> str:
    """Return the MIME media type for a frame file extension."""
    ext = frame_path.suffix.lower()
    mapping = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    return mapping.get(ext, "image/png")


def extract_frame_number(frame_path: Path) -> int:
    """Extract numeric frame index from filename like 'frame_0847.png'."""
    stem = frame_path.stem
    digits = "".join(c for c in stem if c.isdigit())
    return int(digits) if digits else 0


def extract_timestamp_ms(frame_path: Path, fps: float = 30.0) -> float:
    """Estimate timestamp in ms from frame number and FPS."""
    frame_num = extract_frame_number(frame_path)
    return (frame_num / fps) * 1000.0


def build_batch_messages(
    frames: list[Path],
    prompt_template: str,
) -> list[dict[str, Any]]:
    """Build API message payload for a batch of frames.

    Each frame becomes an image_url content block paired with the classification
    prompt. The API's 100-image limit is respected by the caller via batch_size.
    """
    content_blocks: list[dict[str, Any]] = []
    for frame in frames:
        b64 = encode_frame_base64(frame)
        mtype = media_type_for(frame)
        content_blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mtype,
                    "data": b64,
                },
            }
        )

    prompt = build_classification_prompt(
        frame_names=[f.name for f in frames],
        template=prompt_template,
    )
    content_blocks.append({"type": "text", "text": prompt})

    return [{"role": "user", "content": content_blocks}]


def parse_label_response(
    raw_text: str,
    frames: list[Path],
    model_version: str,
    fps: float = 30.0,
) -> tuple[list[FrameLabel], list[dict[str, Any]]]:
    """Parse the model's JSON response into FrameLabel objects.

    Returns (labels, errors) where errors are frames that failed to parse.
    """
    labels: list[FrameLabel] = []
    errors: list[dict[str, Any]] = []

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code fences
        cleaned = raw_text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0].strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            return [], [{"error": f"Failed to parse response: {e}", "raw": raw_text[:500]}]

    if isinstance(data, dict) and "frames" in data:
        entries = data["frames"]
    elif isinstance(data, list):
        entries = data
    else:
        entries = [data]

    frame_lookup = {f.name: f for f in frames}

    for entry in entries:
        try:
            fname = entry.get("filename", entry.get("frame", ""))
            frame_path = frame_lookup.get(fname)
            frame_num = entry.get("frame_number", extract_frame_number(frame_path) if frame_path else 0)

            transition_raw = entry.get("transition_type", entry.get("type", "unknown"))
            try:
                transition = TransitionType(transition_raw.lower().replace(" ", "_"))
            except ValueError:
                transition = TransitionType.UNKNOWN

            conf_raw = entry.get("confidence", "medium")
            try:
                confidence = Confidence(conf_raw.lower())
            except ValueError:
                confidence = Confidence.MEDIUM

            label = FrameLabel(
                frame_number=frame_num,
                timestamp_ms=entry.get("timestamp_ms", extract_timestamp_ms(frame_path, fps) if frame_path else 0.0),
                transition_type=transition,
                confidence=confidence,
                opacity_estimate=entry.get("opacity_estimate"),
                reasoning=entry.get("reasoning", ""),
                model_version=model_version,
            )
            labels.append(label)
        except Exception as e:
            errors.append({"error": str(e), "entry": entry})

    return labels, errors


def chunk_frames(frames: list[Path], batch_size: int) -> list[list[Path]]:
    """Split frame list into batches respecting the API image limit."""
    return [frames[i : i + batch_size] for i in range(0, len(frames), batch_size)]


def run_pipeline(
    config: BatchConfig,
    api_call_fn: Any | None = None,
    fps: float = 30.0,
) -> LabelingReport:
    """Execute the full labeling pipeline.

    Args:
        config: Batch configuration.
        api_call_fn: Callable that takes messages and returns response text.
                     If None, uses a dry-run stub that returns empty labels.
        fps: Video frames per second for timestamp estimation.

    Returns:
        LabelingReport with all batch results.
    """
    frames = discover_frames(config.frames_dir)
    if not frames:
        console.print(f"[yellow]No frames found in {config.frames_dir}[/yellow]")
        return LabelingReport(config=config, batches=[])

    console.print(f"[cyan]Discovered {len(frames)} frames in {config.frames_dir}[/cyan]")

    batches = chunk_frames(frames, config.batch_size)
    console.print(f"[cyan]Split into {len(batches)} batches of up to {config.batch_size}[/cyan]")

    report = LabelingReport(config=config, batches=[])

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Labeling batches", total=len(batches))

        for batch_idx, batch_frames in enumerate(batches):
            start_time = time.time()
            progress.update(task, description=f"Batch {batch_idx + 1}/{len(batches)}")

            messages = build_batch_messages(batch_frames, config.prompt_template)

            if api_call_fn is not None:
                retries = 0
                raw_response = ""
                while retries <= config.max_retries:
                    try:
                        raw_response = api_call_fn(messages)
                        break
                    except Exception as e:
                        retries += 1
                        if retries > config.max_retries:
                            raw_response = ""
                            console.print(f"[red]Batch {batch_idx + 1} failed after {config.max_retries} retries: {e}[/red]")
                        else:
                            console.print(f"[yellow]Retry {retries}/{config.max_retries}: {e}[/yellow]")
                            time.sleep(2 ** retries)

                labels, errors = parse_label_response(raw_response, batch_frames, config.model, fps)
            else:
                labels, errors = [], []
                console.print("[dim]Dry run — no API call made[/dim]")

            duration = time.time() - start_time
            batch_result = BatchResult(
                batch_id=config.batch_id,
                batch_index=batch_idx,
                total_frames=len(batch_frames),
                labeled_count=len(labels),
                skipped_count=len(batch_frames) - len(labels) - len(errors),
                error_count=len(errors),
                labels=labels,
                errors=errors,
                duration_seconds=duration,
            )
            report = report.add_batch(batch_result)
            progress.advance(task)

    return report


def export_labels_csv(report: LabelingReport, output_path: Path) -> None:
    """Write all labels to a CSV file."""
    header = "frame_number,timestamp_ms,transition_type,confidence,opacity_estimate,reasoning,model_version,labeled_at"
    lines = [header]
    for batch in report.batches:
        for label in batch.labels:
            lines.append(label.to_csv_row())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n")
    console.print(f"[green]Exported {report.total_labeled} labels to {output_path}[/green]")


def export_labels_json(report: LabelingReport, output_path: Path) -> None:
    """Write all labels to a JSON file."""
    all_labels = []
    for batch in report.batches:
        for label in batch.labels:
            all_labels.append(label.model_dump(mode="json"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"labels": all_labels, "total": len(all_labels)}, indent=2))
    console.print(f"[green]Exported {len(all_labels)} labels to {output_path}[/green]")
