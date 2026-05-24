"""Evaluation aggregation for C-LoT causal and repair outputs."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List

from .causal.io import (
    causal_dir,
    iter_json_files,
    read_json,
    repair_dir,
    tables_dir,
)
from .causal.metrics import causal_trace_rows, repair_trace_rows, summarize_causal_traces


def _write_summary(path: str, summary: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as file:
        if not fieldnames:
            file.write("")
            return
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def causal_evaluate(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct-Lite",
    dataset_name: str = "aqua",
    method: str = "cot",
    start_index: int = 0,
    end_index: int = 2,
    save_root: str = "exp-data",
    overwrite: bool = True,
    debug: bool = False,
    **_: Any,
) -> Dict[str, Any]:
    """Aggregate C-LoT metrics and write summary tables."""
    print("==> Evaluating causal and repair outputs")
    table_dir = tables_dir(save_root, dataset_name)
    os.makedirs(table_dir, exist_ok=True)

    causal_files = iter_json_files(
        directory=causal_dir(save_root, dataset_name),
        suffix=".causal.json",
        model_name=model_name,
        method=method,
        dataset_name=dataset_name,
    )
    repair_files = iter_json_files(
        directory=repair_dir(save_root, dataset_name),
        suffix=".repair.json",
        model_name=model_name,
        method=method,
        dataset_name=dataset_name,
    )

    def in_range(path: str) -> bool:
        try:
            idx = int(os.path.basename(path).split("--")[-1].split(".")[0])
        except (ValueError, IndexError):
            return False
        return start_index <= idx < end_index

    causal_files = [path for path in causal_files if in_range(path)]
    repair_files = [path for path in repair_files if in_range(path)]

    causal_rows: List[Dict[str, Any]] = []
    for path in causal_files:
        causal_rows.extend(causal_trace_rows(read_json(path)))

    repair_rows: List[Dict[str, Any]] = []
    for path in repair_files:
        repair_rows.extend(repair_trace_rows(read_json(path)))

    causal_summary = summarize_causal_traces(causal_rows)

    if repair_rows:
        repair_acc = sum(1 for row in repair_rows if row["repaired_correctness"]) / len(repair_rows)
        wrong_to_correct = sum(1 for row in repair_rows if row["wrong_to_correct"])
        correct_to_wrong = sum(1 for row in repair_rows if row["correct_to_wrong"])
    else:
        repair_acc = causal_summary["original_acc"]
        wrong_to_correct = 0
        correct_to_wrong = 0

    summary: Dict[str, Any] = {
        "dataset": dataset_name,
        "model": model_name,
        "method": method,
        "num_causal_files": len(causal_files),
        "num_repair_files": len(repair_files),
        "num_traces": len(causal_rows),
        "original_acc": causal_summary["original_acc"],
        "repair_acc": repair_acc,
        "repair_gain": repair_acc - causal_summary["original_acc"],
        "wrong_to_correct": wrong_to_correct,
        "correct_to_wrong": correct_to_wrong,
        "mean_causal_importance": causal_summary["mean_causal_importance"],
        "mean_harmfulness": causal_summary["mean_harmfulness"],
        "mean_faithfulness_score": causal_summary["mean_faithfulness_score"],
        "harmfulness_correct_wrong_gap": causal_summary["harmfulness_correct_wrong_gap"],
        "faithfulness_correct_wrong_gap": causal_summary["faithfulness_correct_wrong_gap"],
    }

    short = model_name.split("/")[-1] if "/" in model_name else model_name
    prefix = f"{short}--{method}--{dataset_name}"
    causal_csv = os.path.join(table_dir, f"{prefix}--causal_traces.csv")
    repair_csv = os.path.join(table_dir, f"{prefix}--repair_traces.csv")
    summary_json = os.path.join(table_dir, f"{prefix}--summary.json")
    summary_csv = os.path.join(table_dir, f"{prefix}--summary.csv")

    if overwrite or not os.path.exists(causal_csv):
        _write_csv(causal_csv, causal_rows)
    if overwrite or not os.path.exists(repair_csv):
        _write_csv(repair_csv, repair_rows)
    if overwrite or not os.path.exists(summary_csv):
        _write_csv(summary_csv, [summary])
    if overwrite or not os.path.exists(summary_json):
        _write_summary(summary_json, summary)

    if debug:
        print(json.dumps(summary, indent=2))
    print(f"==> Saved tables under: {table_dir}")
    return summary
