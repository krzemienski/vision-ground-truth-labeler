# Vision Ground Truth Labeler

> How Claude's vision API turned raw video frames into labeled training data — and what happened when we hit the 100-image API wall

Batch-process video frames through Claude's vision API to generate ground truth labels for transition detection. Built to label 2,224 frames for a YouTube transition detector, this pipeline handles the 100-image API limit through intelligent batching, exponential retry, and structured JSON parsing of model responses.

## Architecture

```mermaid
flowchart LR
    A[Video Frames<br/>PNG/JPG/WebP] --> B[Frame Discovery<br/>& Sorting]
    B --> C[Batch Chunker<br/>≤100 per batch]
    C --> D[Base64 Encoder<br/>+ Prompt Builder]
    D --> E[Vision API<br/>Claude Sonnet]
    E --> F[JSON Parser<br/>+ Error Recovery]
    F --> G[FrameLabel<br/>Objects]
    G --> H[CSV / JSON<br/>Export]

    style E fill:#6366f1,color:#fff
    style C fill:#22d3ee,color:#000
```

## Quick Start

```bash
git clone https://github.com/krzemienski/vision-ground-truth-labeler.git
cd vision-ground-truth-labeler
pip install -e .
```

## Usage

```bash
# Scan frames directory for statistics
labeler scan ./frames/

# Label frames with default settings (batches of 20)
labeler label ./frames/ --output labels.csv --batch-size 20

# Label with JSON output and custom model
labeler label ./frames/ -o results.json --format json --model claude-sonnet-4-20250514

# Dry run (no API calls)
labeler label ./frames/ --dry-run --batch-size 50

# View report from existing labels
labeler report labels.csv
```

### Python API

```python
from labeler.models import BatchConfig
from labeler.pipeline import run_pipeline, export_labels_csv

config = BatchConfig(
    batch_id="my-video",
    frames_dir=Path("./frames"),
    output_path=Path("./labels.csv"),
    batch_size=20,
    model="claude-sonnet-4-20250514",
)

report = run_pipeline(config, api_call_fn=my_api_function, fps=30.0)
export_labels_csv(report, Path("./labels.csv"))

print(f"Labeled {report.total_labeled}/{report.total_frames} frames")
print(f"Distribution: {report.transition_distribution()}")
```

### Transition Types

The labeler classifies frames into seven transition categories:

| Type | Description |
|------|-------------|
| `hard_cut` | Instantaneous scene change |
| `dissolve` | Cross-fade between scenes |
| `fade_in` | Fade from black/white |
| `fade_out` | Fade to black/white |
| `wipe` | Directional scene transition |
| `no_transition` | Continuous scene (no transition) |
| `unknown` | Could not classify |

## From the Blog

This is the companion repo for [Agentic Development #22: 2,224 Frames, One Vision Model: Building Ground Truth at Scale](https://agenticdevelopment.com/posts/post-22-vision-ground-truth-labeling).

Key findings from the post:
- Batch size of 20 frames hit the sweet spot between throughput and accuracy
- The 100-image API wall required chunking — sending all 2,224 frames in one call is not possible
- JSON response parsing needed fallback extraction from markdown code fences
- The vision model achieved sufficient accuracy to serve as a first-pass labeler, reducing manual review from 18 hours to under 3

## License

MIT
