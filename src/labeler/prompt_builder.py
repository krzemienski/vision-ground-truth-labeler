"""Prompt templates for vision model frame classification."""

from __future__ import annotations

DEFAULT_CLASSIFICATION_PROMPT = """Analyze the following video frames and classify each one.

For each frame, determine:
1. **transition_type**: One of: hard_cut, dissolve, fade_in, fade_out, wipe, no_transition
2. **confidence**: One of: high, medium, low
3. **opacity_estimate**: If a dissolve or fade, estimate opacity (0.0-1.0). Null otherwise.
4. **reasoning**: Brief explanation of why you chose this classification.

Frames to classify: {frame_names}

Respond with valid JSON in this exact format:
{{
  "frames": [
    {{
      "filename": "frame_0001.png",
      "frame_number": 1,
      "transition_type": "hard_cut",
      "confidence": "high",
      "opacity_estimate": null,
      "reasoning": "Sharp discontinuity between scenes with no blending"
    }}
  ]
}}

Important:
- Examine pixel patterns at frame boundaries for blending artifacts
- Dissolves show two overlapping scenes with partial opacity
- Hard cuts show complete scene changes with no intermediate blending
- Fades transition to/from solid black or white
- Wipes show a moving boundary between two scenes
- If unsure, classify as "unknown" with confidence "low"
"""

COMPARISON_PROMPT = """Compare these adjacent video frames to detect transitions.

Frame pairs: {frame_names}

For each consecutive pair, determine if a transition is occurring between them.
Look for:
- Sudden scene changes (hard cut)
- Gradual blending of two scenes (dissolve)
- Progressive darkening or lightening (fade)
- Moving boundary between scenes (wipe)

Respond with valid JSON:
{{
  "frames": [
    {{
      "filename": "frame_0001.png",
      "transition_type": "no_transition",
      "confidence": "high",
      "opacity_estimate": null,
      "reasoning": "Same scene, no visible changes"
    }}
  ]
}}
"""


def build_classification_prompt(
    frame_names: list[str],
    template: str = "",
) -> str:
    """Build the classification prompt with frame names injected.

    Args:
        frame_names: List of frame filenames in this batch.
        template: Optional custom prompt template. Uses default if empty.

    Returns:
        Formatted prompt string.
    """
    tmpl = template if template else DEFAULT_CLASSIFICATION_PROMPT
    names_str = ", ".join(frame_names)
    return tmpl.format(frame_names=names_str)


def build_comparison_prompt(frame_names: list[str]) -> str:
    """Build a comparison prompt for adjacent frame analysis."""
    names_str = ", ".join(frame_names)
    return COMPARISON_PROMPT.format(frame_names=names_str)
