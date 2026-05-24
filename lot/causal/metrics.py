"""Aggregation metrics for C-LoT causal and repair outputs."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np

from .features import safe_float


def mean(values: Iterable[float]) -> float:
    values = [float(value) for value in values]
    return float(np.mean(values)) if values else 0.0


def summarize_causal_traces(causal_rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate per-trace causal rows."""
    if not causal_rows:
        return {
            "original_acc": 0.0,
            "mean_causal_importance": 0.0,
            "mean_harmfulness": 0.0,
            "mean_faithfulness_score": 0.0,
            "harmfulness_correct_wrong_gap": 0.0,
            "faithfulness_correct_wrong_gap": 0.0,
        }

    correct_rows = [row for row in causal_rows if row.get("correctness")]
    wrong_rows = [row for row in causal_rows if not row.get("correctness")]

    correct_harm = mean(row["max_harmfulness"] for row in correct_rows)
    wrong_harm = mean(row["max_harmfulness"] for row in wrong_rows)
    correct_faith = mean(row["mean_faithfulness_score"] for row in correct_rows)
    wrong_faith = mean(row["mean_faithfulness_score"] for row in wrong_rows)

    return {
        "original_acc": mean(1.0 if row.get("correctness") else 0.0 for row in causal_rows),
        "mean_causal_importance": mean(row["mean_causal_importance"] for row in causal_rows),
        "mean_harmfulness": mean(row["max_harmfulness"] for row in causal_rows),
        "mean_faithfulness_score": mean(row["mean_faithfulness_score"] for row in causal_rows),
        "harmfulness_correct_wrong_gap": float(wrong_harm - correct_harm),
        "faithfulness_correct_wrong_gap": float(correct_faith - wrong_faith),
    }


def causal_trace_rows(causal_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten one causal JSON file to per-trace metric rows."""
    rows = []
    for trace in causal_data.get("traces", []):
        summary = trace.get("trace_summary", {})
        rows.append(
            {
                "dataset": causal_data.get("dataset"),
                "model": causal_data.get("model"),
                "method": causal_data.get("method"),
                "example_id": causal_data.get("example_id"),
                "trace_id": trace.get("trace_id"),
                "pred": trace.get("pred"),
                "correctness": bool(trace.get("correctness")),
                "mean_causal_importance": safe_float(summary.get("mean_causal_importance")),
                "max_causal_importance": safe_float(summary.get("max_causal_importance")),
                "max_harmfulness": safe_float(summary.get("max_harmfulness")),
                "min_faithfulness_score": safe_float(summary.get("min_faithfulness_score")),
                "mean_faithfulness_score": safe_float(summary.get("mean_faithfulness_score")),
                "turning_step": summary.get("turning_step"),
                "harmful_step": summary.get("harmful_step"),
                "most_causal_step": summary.get("most_causal_step"),
            }
        )
    return rows


def repair_trace_rows(repair_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten one repair JSON file to per-trace metric rows."""
    rows = []
    for trace in repair_data.get("traces", []):
        rows.append(
            {
                "dataset": repair_data.get("dataset"),
                "model": repair_data.get("model"),
                "method": repair_data.get("method"),
                "example_id": repair_data.get("example_id"),
                "trace_id": trace.get("trace_id"),
                "original_correctness": bool(trace.get("original_correctness")),
                "repaired_correctness": bool(trace.get("repaired_correctness")),
                "repaired": bool(trace.get("repaired")),
                "harmfulness": safe_float(trace.get("harmfulness")),
                "wrong_to_correct": bool(trace.get("wrong_to_correct")),
                "correct_to_wrong": bool(trace.get("correct_to_wrong")),
            }
        )
    return rows
