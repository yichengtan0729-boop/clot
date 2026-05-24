"""Causal repair helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .features import safe_float
from .prompts import build_repair_prompt


def find_most_harmful_step(trace: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the most harmful step dictionary for a trace."""
    steps = trace.get("steps", [])
    if not steps:
        return None
    return max(steps, key=lambda step: safe_float(step.get("harmfulness")))


def should_repair(trace: Dict[str, Any], threshold: float) -> bool:
    step = find_most_harmful_step(trace)
    return step is not None and safe_float(step.get("harmfulness")) > threshold


def make_repair_prompt(trace: Dict[str, Any], causal_data: Dict[str, Any]) -> str:
    step = find_most_harmful_step(trace)
    harmful_step_idx = int(step.get("step_idx", 0)) if step else 0
    return build_repair_prompt(
        model_input=causal_data.get("model_input", ""),
        answers=causal_data.get("answers", []),
        thoughts=trace.get("thoughts", []),
        harmful_step_idx=harmful_step_idx,
    )
