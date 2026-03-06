"""Data models for frame labeling pipeline."""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TransitionType(str, Enum):
    """Video transition types that the labeler can classify."""

    HARD_CUT = "hard_cut"
    DISSOLVE = "dissolve"
    FADE_IN = "fade_in"
    FADE_OUT = "fade_out"
    WIPE = "wipe"
    NO_TRANSITION = "no_transition"
    UNKNOWN = "unknown"


class Confidence(str, Enum):
    """Confidence level of a label assignment."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class FrameLabel(BaseModel):
    """A single frame's ground truth label."""

    frame_number: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0.0)
    transition_type: TransitionType
    confidence: Confidence
    opacity_estimate: float | None = Field(default=None, ge=0.0, le=1.0)
    reasoning: str = ""
    model_version: str = ""
    labeled_at: datetime = Field(default_factory=datetime.now)

    def to_csv_row(self) -> str:
        """Serialize to a CSV row."""
        return (
            f"{self.frame_number},{self.timestamp_ms},{self.transition_type.value},"
            f"{self.confidence.value},{self.opacity_estimate or ''},"
            f'"{self.reasoning}",{self.model_version},{self.labeled_at.isoformat()}'
        )


class BatchConfig(BaseModel):
    """Configuration for a labeling batch."""

    batch_id: str
    frames_dir: Path
    output_path: Path
    batch_size: int = Field(default=20, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0)
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    model: str = "claude-sonnet-4-20250514"
    prompt_template: str = ""

    def frame_checksum(self, frame_path: Path) -> str:
        """Compute SHA-256 checksum for a frame file."""
        content = frame_path.read_bytes()
        return hashlib.sha256(content).hexdigest()[:16]


class BatchResult(BaseModel):
    """Results from processing a single batch of frames."""

    batch_id: str
    batch_index: int
    total_frames: int
    labeled_count: int
    skipped_count: int
    error_count: int
    labels: list[FrameLabel]
    errors: list[dict[str, Any]] = Field(default_factory=list)
    duration_seconds: float = 0.0

    @property
    def success_rate(self) -> float:
        """Fraction of frames successfully labeled."""
        if self.total_frames == 0:
            return 0.0
        return self.labeled_count / self.total_frames


class LabelingReport(BaseModel):
    """Aggregate report across all batches."""

    config: BatchConfig
    batches: list[BatchResult]
    total_frames: int = 0
    total_labeled: int = 0
    total_errors: int = 0
    started_at: datetime = Field(default_factory=datetime.now)
    completed_at: datetime | None = None

    def add_batch(self, result: BatchResult) -> "LabelingReport":
        """Return a new report with the batch result added."""
        return self.model_copy(
            update={
                "batches": [*self.batches, result],
                "total_frames": self.total_frames + result.total_frames,
                "total_labeled": self.total_labeled + result.labeled_count,
                "total_errors": self.total_errors + result.error_count,
            }
        )

    @property
    def overall_success_rate(self) -> float:
        """Overall success rate across all batches."""
        if self.total_frames == 0:
            return 0.0
        return self.total_labeled / self.total_frames

    def transition_distribution(self) -> dict[str, int]:
        """Count labels by transition type."""
        counts: dict[str, int] = {}
        for batch in self.batches:
            for label in batch.labels:
                key = label.transition_type.value
                counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))
