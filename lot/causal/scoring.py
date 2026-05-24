"""Perplexity-to-probability scoring utilities for C-LoT."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def softmax_negative_perplexity(perplexities: List[float]) -> List[float]:
    """Convert answer perplexities into normalized probabilities."""
    values = np.asarray(perplexities, dtype=float)
    if values.size == 0:
        return []
    if not np.isfinite(values).all():
        finite_values = values[np.isfinite(values)]
        replacement = float(np.max(finite_values)) if finite_values.size else 1.0
        values = np.where(np.isfinite(values), values, replacement)
    logits = -values
    logits = logits - np.max(logits)
    exp_logits = np.exp(logits)
    denom = float(np.sum(exp_logits))
    if denom <= 0:
        return (np.ones_like(exp_logits) / len(exp_logits)).tolist()
    return (exp_logits / denom).tolist()


def _debug_perplexities(state: str, answers: List[str]) -> List[float]:
    base = (sum(ord(char) for char in state) % 17) / 100.0
    return [1.0 + base + idx * 0.1 for idx, _ in enumerate(answers)]


def score_answer_distribution(
    model: Any,
    state: str,
    answers: List[str],
    debug: bool = False,
) -> Dict[str, Any]:
    """Score ``p(answer | state)`` with the model perplexity interface."""
    if not answers:
        raise ValueError("Cannot score answer distribution with an empty answer list")

    if debug:
        perplexities = _debug_perplexities(state, answers)
    else:
        perplexities = model.get_perplexity(state, answers)

    perplexities = [float(value) for value in perplexities]
    probabilities = softmax_negative_perplexity(perplexities)
    pred_idx = int(np.argmax(probabilities)) if probabilities else -1
    return {
        "perplexities": perplexities,
        "answer_probs": probabilities,
        "pred_idx": pred_idx,
    }


def get_gt_probability(score: Dict[str, Any], gt_idx: int) -> float:
    """Read the ground-truth probability from a scoring result."""
    probs = score.get("answer_probs", [])
    if gt_idx < 0 or gt_idx >= len(probs):
        raise IndexError(f"gt_idx={gt_idx} is outside answer_probs length {len(probs)}")
    return float(probs[gt_idx])
