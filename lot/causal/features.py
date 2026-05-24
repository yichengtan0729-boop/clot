"""Trace normalization and feature helpers for C-LoT."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional


TraceDict = Dict[str, Any]


def coerce_bool(value: Any) -> bool:
    """Convert common serialized truth values into bools."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "correct"}
    return bool(value)


def normalize_trace(trace: Any, trace_id: int = 0) -> TraceDict:
    """Normalize old list traces and new dict traces to one schema.

    Old LoT files store traces as ``[thoughts, pred, correctness]``. New C-LoT
    files store dictionaries with richer metadata. This function accepts both.
    """
    if isinstance(trace, Mapping):
        thoughts = trace.get("thoughts", [])
        if isinstance(thoughts, str):
            thoughts = [line.strip() for line in thoughts.splitlines() if line.strip()]
        thoughts = [str(thought).strip() for thought in thoughts if str(thought).strip()]
        raw_response = str(trace.get("raw_response", "\n".join(thoughts)))
        pred = str(trace.get("pred", ""))
        correctness = coerce_bool(trace.get("correctness", False))
        normalized_id = int(trace.get("trace_id", trace_id))
        return {
            "trace_id": normalized_id,
            "thoughts": thoughts,
            "raw_response": raw_response,
            "pred": pred,
            "correctness": correctness,
        }

    if isinstance(trace, (list, tuple)) and len(trace) >= 3:
        thoughts_raw, pred, correctness = trace[:3]
        if isinstance(thoughts_raw, str):
            thoughts = [line.strip() for line in thoughts_raw.splitlines() if line.strip()]
        else:
            thoughts = [str(thought).strip() for thought in thoughts_raw if str(thought).strip()]
        return {
            "trace_id": trace_id,
            "thoughts": thoughts,
            "raw_response": "\n".join(thoughts),
            "pred": str(pred),
            "correctness": coerce_bool(correctness),
        }

    raise ValueError(f"Unsupported trace format at trace_id={trace_id}: {type(trace)!r}")


def normalize_traces(traces: Iterable[Any]) -> List[TraceDict]:
    """Normalize a list of traces while assigning stable ids when needed."""
    return [normalize_trace(trace, trace_id=i) for i, trace in enumerate(traces)]


def answer_label(answer: Any) -> str:
    """Extract a compact answer label from an answer string."""
    text = str(answer).strip()
    if not text:
        return ""

    lowered = text.lower()
    if lowered in {"true", "false", "yes", "no"}:
        return lowered

    patterns = [
        r"answer\s+is\s*:?\s*([A-E])\b",
        r"^\s*([A-E])[\.\)]\s+",
        r"\b([A-E])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()

    return text


def infer_gt_idx(
    answers: List[str],
    answer_gt_short: Any,
    answer_gt_full: Optional[str] = None,
) -> int:
    """Infer the ground-truth answer index inside the answer candidate list."""
    if not answers:
        raise ValueError("Cannot infer gt_idx because answers is empty")

    short = answer_label(answer_gt_short)
    full = str(answer_gt_full or "").strip()
    normalized_answers = [str(answer).strip() for answer in answers]

    if full and full in normalized_answers:
        return normalized_answers.index(full)

    for idx, answer in enumerate(normalized_answers):
        if answer_label(answer) == short:
            return idx

    if short in {"A", "B", "C", "D", "E"}:
        idx = ord(short) - ord("A")
        if 0 <= idx < len(answers):
            return idx

    raise ValueError(
        f"Could not match ground-truth answer {answer_gt_short!r} to answers {answers!r}"
    )


def default_answers(answer_gt_short: Any, existing_answers: Optional[List[str]] = None) -> List[str]:
    """Return existing answers or a conservative multiple-choice fallback."""
    if existing_answers:
        return [str(answer) for answer in existing_answers]

    short = answer_label(answer_gt_short)
    if short in {"yes", "no", "true", "false"}:
        return ["Answer is: yes", "Answer is: no"]
    if short in {"A", "B", "C", "D"}:
        return [f"Answer is: {letter}" for letter in ["A", "B", "C", "D"]]
    return [f"Answer is: {letter}" for letter in ["A", "B", "C", "D", "E"]]


def safe_float(value: Any, default: float = 0.0) -> float:
    """Convert numeric values while guarding against NaN/inf."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(result) or math.isinf(result):
        return default
    return result


def summarize_trace_steps(steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-trace causal summary statistics."""
    if not steps:
        return {
            "mean_causal_importance": 0.0,
            "max_causal_importance": 0.0,
            "max_harmfulness": 0.0,
            "min_faithfulness_score": 0.0,
            "mean_faithfulness_score": 0.0,
            "turning_step": None,
            "harmful_step": None,
            "most_causal_step": None,
        }

    causal_values = [safe_float(step.get("causal_importance")) for step in steps]
    harmful_values = [safe_float(step.get("harmfulness")) for step in steps]
    faithfulness_values = [safe_float(step.get("faithfulness_score")) for step in steps]
    turning_values = [safe_float(step.get("turning_point_score")) for step in steps]

    most_causal_idx = int(max(range(len(steps)), key=lambda idx: causal_values[idx]))
    harmful_idx = int(max(range(len(steps)), key=lambda idx: harmful_values[idx]))
    turning_idx = int(max(range(len(steps)), key=lambda idx: turning_values[idx]))

    return {
        "mean_causal_importance": float(sum(causal_values) / len(causal_values)),
        "max_causal_importance": float(causal_values[most_causal_idx]),
        "max_harmfulness": float(harmful_values[harmful_idx]),
        "min_faithfulness_score": float(min(faithfulness_values)),
        "mean_faithfulness_score": float(sum(faithfulness_values) / len(faithfulness_values)),
        "turning_step": int(steps[turning_idx].get("step_idx", turning_idx)),
        "harmful_step": int(steps[harmful_idx].get("step_idx", harmful_idx)),
        "most_causal_step": int(steps[most_causal_idx].get("step_idx", most_causal_idx)),
    }
