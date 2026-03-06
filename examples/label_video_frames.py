"""Example: Label video frames for transition detection.

This example demonstrates scanning a frames directory, configuring
a batch labeling job, and exporting results to CSV.

Usage:
    python examples/label_video_frames.py ./frames/ --output labels.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

from labeler.models import BatchConfig, LabelingReport, TransitionType
from labeler.pipeline import discover_frames, chunk_frames, export_labels_csv


def main() -> None:
    frames_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./frames")
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("./labels.csv")

    if not frames_dir.exists():
        print(f"Creating sample frames directory at {frames_dir}")
        frames_dir.mkdir(parents=True, exist_ok=True)
        # Create placeholder frame files for demonstration
        for i in range(10):
            (frames_dir / f"frame_{i:04d}.png").write_bytes(b"")
        print(f"Created 10 placeholder frames in {frames_dir}")

    # Discover frames
    frames = discover_frames(frames_dir)
    print(f"Found {len(frames)} frames in {frames_dir}")

    # Show chunking strategy
    config = BatchConfig(
        batch_id="example-video",
        frames_dir=frames_dir,
        output_path=output_path,
        batch_size=20,
        model="claude-sonnet-4-20250514",
    )

    chunks = chunk_frames(frames, config.batch_size)
    print(f"Would process in {len(chunks)} batches of up to {config.batch_size}")

    # Show transition type distribution (with dummy data)
    print("\nTransition types available:")
    for t in TransitionType:
        print(f"  - {t.value}")

    print(f"\nTo run actual labeling, use: labeler label {frames_dir} -o {output_path}")


if __name__ == "__main__":
    main()
