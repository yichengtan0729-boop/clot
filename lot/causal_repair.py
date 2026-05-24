"""Causal repair pipeline for C-LoT."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional

from tqdm import tqdm

from .causal.io import (
    causal_dir,
    iter_json_files,
    read_json,
    repair_path,
    write_json,
)
from .causal.repair import find_most_harmful_step, make_repair_prompt, should_repair
from .datasets import extract_answer_from_response, load_dataset, parse_thoughts


def _fallback_answer_pattern(answers: list[str]) -> str:
    labels = []
    for answer in answers:
        match = re.search(r"\b([A-E])\b", str(answer))
        if match:
            labels.append(match.group(1))
    if labels:
        return "|".join(sorted(set(labels)))
    return r"yes|no|true|false|A|B|C|D|E"


def _load_answer_pattern(
    dataset_name: str,
    data_path: str,
    answers: list[str],
    answer_field: str,
    options_field: str,
    question_field: str,
) -> str:
    if not os.path.exists(data_path):
        return _fallback_answer_pattern(answers)
    try:
        dataset = load_dataset(
            dataset_name,
            data_path,
            answer_field=answer_field,
            options_field=options_field,
            question_field=question_field,
        )
        return getattr(dataset, "answer_pattern", _fallback_answer_pattern(answers))
    except Exception:
        return _fallback_answer_pattern(answers)


def _generate_repair(
    model: Any,
    prompt: str,
    debug: bool,
    max_tokens: int,
) -> str:
    if debug:
        return "Debug repair skipped.\nAnswer is: DEBUG"
    output = model.generate(prompt, max_tokens=max_tokens, temperature=0.2, top_p=0.9)
    return output.text[0] if output.text else ""


def causal_repair(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct-Lite",
    port: int = 8000,
    dataset_name: str = "aqua",
    data_path: str = "lot/data/aqua.jsonl",
    method: str = "cot",
    start_index: int = 0,
    end_index: int = 2,
    save_root: str = "exp-data",
    max_tokens: int = 1000,
    local: bool = False,
    local_api_key: str = "token-abc123",
    repair_threshold: float = 0.05,
    overwrite: bool = False,
    debug: bool = False,
    answer_field: str = "correct",
    options_field: str = "options",
    question_field: str = "question",
    **_: Any,
) -> Dict[int, Dict[str, Any]]:
    """Repair traces whose most harmful step crosses the given threshold."""
    print(f"==> Running causal repair with threshold={repair_threshold}")
    files = iter_json_files(
        directory=causal_dir(save_root, dataset_name),
        suffix=".causal.json",
        model_name=model_name,
        method=method,
        dataset_name=dataset_name,
    )
    files = [
        path
        for path in files
        if start_index <= int(os.path.basename(path).split("--")[-1].split(".")[0]) < end_index
    ]
    if not files:
        print("==> No causal files found to repair")
        return {}

    pending = []
    for path in files:
        example_id = int(os.path.basename(path).split("--")[-1].split(".")[0])
        out_path = repair_path(save_root, dataset_name, model_name, method, example_id)
        if not os.path.exists(out_path) or overwrite or debug:
            pending.append(path)

    if not pending:
        print("==> Skip: all repair files already exist")
        return {}

    model = None
    if not debug:
        from .models import opensource_API_models

        model = opensource_API_models(
            model=model_name,
            max_tokens=max_tokens,
            port=port,
            local=local,
            local_api_key=local_api_key,
        )

    results: Dict[int, Dict[str, Any]] = {}
    for path in tqdm(pending, desc="Repair examples"):
        causal_data = read_json(path)
        example_id = int(causal_data.get("example_id"))
        out_path = repair_path(save_root, dataset_name, model_name, method, example_id)
        answer_pattern = _load_answer_pattern(
            dataset_name=dataset_name,
            data_path=data_path,
            answers=causal_data.get("answers", []),
            answer_field=answer_field,
            options_field=options_field,
            question_field=question_field,
        )
        answer_gt_short = str(causal_data.get("answer_gt_short"))

        repair_data: Dict[str, Any] = {
            "dataset": causal_data.get("dataset", dataset_name),
            "model": causal_data.get("model", model_name),
            "method": causal_data.get("method", method),
            "example_id": example_id,
            "repair_threshold": repair_threshold,
            "traces": [],
            "summary": {},
        }

        for trace in causal_data.get("traces", []):
            harmful_step = find_most_harmful_step(trace)
            harmfulness = float(harmful_step.get("harmfulness", 0.0)) if harmful_step else 0.0
            do_repair = should_repair(trace, repair_threshold)
            prompt: Optional[str] = None
            response = ""
            repaired_pred = trace.get("pred", "")
            repaired_thoughts = trace.get("thoughts", [])

            if do_repair:
                prompt = make_repair_prompt(trace, causal_data)
                response = _generate_repair(
                    model=model,
                    prompt=prompt,
                    debug=debug,
                    max_tokens=max_tokens,
                )
                repaired_pred = extract_answer_from_response(response, pattern=answer_pattern)
                repaired_thoughts = parse_thoughts(response)

            original_correctness = bool(trace.get("correctness"))
            repaired_correctness = str(repaired_pred) == answer_gt_short if do_repair else original_correctness

            repair_trace = {
                "trace_id": trace.get("trace_id"),
                "original_pred": trace.get("pred"),
                "original_correctness": original_correctness,
                "harmful_step": harmful_step.get("step_idx") if harmful_step else None,
                "harmfulness": harmfulness,
                "repaired": do_repair,
                "repair_prompt": prompt,
                "repaired_response": response,
                "repaired_thoughts": repaired_thoughts,
                "repaired_pred": repaired_pred,
                "repaired_correctness": repaired_correctness,
                "wrong_to_correct": (not original_correctness) and repaired_correctness,
                "correct_to_wrong": original_correctness and (not repaired_correctness),
            }
            repair_data["traces"].append(repair_trace)
            if not debug:
                write_json(out_path, repair_data)

        traces = repair_data["traces"]
        total = len(traces)
        original_correct = sum(1 for trace in traces if trace["original_correctness"])
        repaired_correct = sum(1 for trace in traces if trace["repaired_correctness"])
        wrong_to_correct = sum(1 for trace in traces if trace["wrong_to_correct"])
        correct_to_wrong = sum(1 for trace in traces if trace["correct_to_wrong"])
        repair_data["summary"] = {
            "num_traces": total,
            "original_correct": original_correct,
            "repaired_correct": repaired_correct,
            "original_accuracy": original_correct / total if total else 0.0,
            "repaired_accuracy": repaired_correct / total if total else 0.0,
            "wrong_to_correct": wrong_to_correct,
            "correct_to_wrong": correct_to_wrong,
        }

        if not debug:
            write_json(out_path, repair_data)
            print(f"==> Saved repair file: {out_path}")
        results[example_id] = repair_data

    return results
