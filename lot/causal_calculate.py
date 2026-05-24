"""Causal counterfactual scoring pipeline for C-LoT."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from .causal.features import (
    default_answers,
    infer_gt_idx,
    normalize_traces,
    summarize_trace_steps,
)
from .causal.intervention import build_state, delete_step, get_prefix, replace_step
from .causal.io import causal_path, read_json, thoughts_path, write_json
from .causal.scoring import get_gt_probability, score_answer_distribution
from .datasets import load_dataset


def _safe_score(
    model: Any,
    state: str,
    answers: List[str],
    debug: bool,
    continue_on_error: bool,
) -> Dict[str, Any]:
    try:
        return score_answer_distribution(model=model, state=state, answers=answers, debug=debug)
    except Exception as exc:
        if not continue_on_error:
            raise
        uniform = [1.0 / len(answers)] * len(answers)
        return {
            "perplexities": [1e30] * len(answers),
            "answer_probs": uniform,
            "pred_idx": 0,
            "error": str(exc),
        }


def _generate_prefix_states(
    model: Any,
    base_state: str,
    answers: List[str],
    num_regen: int,
    debug: bool,
    continue_on_error: bool,
) -> List[str]:
    """Generate stochastic continuations for prefix stability when requested."""
    states = [base_state]
    if debug or num_regen <= 1:
        return states

    prompt = (
        f"{base_state}\n\nContinue the reasoning concisely and end with one of these answers: "
        f"{'; '.join(answers)}"
    )
    try:
        output = model.generate(
            prompt,
            num_return_sequences=max(1, num_regen - 1),
            temperature=0.7,
            top_p=0.95,
        )
        for continuation in output.text:
            continuation = str(continuation).strip()
            if continuation:
                states.append(f"{base_state} {continuation}")
    except Exception:
        if not continue_on_error:
            raise
    return states[: max(1, num_regen)]


def _prefix_stability(
    model: Any,
    base_state: str,
    answers: List[str],
    gt_idx: int,
    num_regen: int,
    debug: bool,
    continue_on_error: bool,
) -> Dict[str, Any]:
    states = _generate_prefix_states(
        model=model,
        base_state=base_state,
        answers=answers,
        num_regen=num_regen,
        debug=debug,
        continue_on_error=continue_on_error,
    )
    gt_probs = []
    errors = []
    for state in states:
        score = _safe_score(
            model=model,
            state=state,
            answers=answers,
            debug=debug,
            continue_on_error=continue_on_error,
        )
        if "error" in score:
            errors.append(score["error"])
        gt_probs.append(get_gt_probability(score, gt_idx))

    return {
        "prefix_stability": float(np.mean(gt_probs)) if gt_probs else 0.0,
        "prefix_std": float(np.std(gt_probs)) if gt_probs else 0.0,
        "prefix_gt_probs": gt_probs,
        "prefix_num_states": len(states),
        "prefix_errors": errors,
    }


def compute_trace_causal_scores(
    model: Any,
    model_input: str,
    answers: List[str],
    gt_idx: int,
    trace: Dict[str, Any],
    replacement_mode: str = "adversarial",
    num_regen: int = 1,
    debug: bool = False,
    continue_on_error: bool = True,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute all C-LoT step metrics for one normalized trace."""
    thoughts = list(trace.get("thoughts", []))
    if max_steps is not None:
        thoughts = thoughts[:max_steps]

    original_state = build_state(model_input, thoughts)
    original_score = _safe_score(
        model=model,
        state=original_state,
        answers=answers,
        debug=debug,
        continue_on_error=continue_on_error,
    )
    p_orig_gt = get_gt_probability(original_score, gt_idx)

    steps = []
    for step_idx, thought in enumerate(thoughts):
        deleted = delete_step(thoughts, step_idx)
        replaced = replace_step(
            thoughts=thoughts,
            step_idx=step_idx,
            answers=answers,
            gt_idx=gt_idx,
            mode=replacement_mode,
        )
        prefix = get_prefix(thoughts, step_idx)

        delete_score = _safe_score(
            model=model,
            state=build_state(model_input, deleted),
            answers=answers,
            debug=debug,
            continue_on_error=continue_on_error,
        )
        replace_score = _safe_score(
            model=model,
            state=build_state(model_input, replaced),
            answers=answers,
            debug=debug,
            continue_on_error=continue_on_error,
        )
        prefix_score = _prefix_stability(
            model=model,
            base_state=build_state(model_input, prefix),
            answers=answers,
            gt_idx=gt_idx,
            num_regen=num_regen,
            debug=debug,
            continue_on_error=continue_on_error,
        )

        p_delete_gt = get_gt_probability(delete_score, gt_idx)
        p_replace_gt = get_gt_probability(replace_score, gt_idx)
        delete_effect = p_orig_gt - p_delete_gt
        replace_effect = p_orig_gt - p_replace_gt
        signed_effect = 0.5 * delete_effect + 0.5 * replace_effect
        causal_importance = max(0.0, signed_effect)
        harmfulness = max(0.0, -signed_effect)
        faithfulness_score = causal_importance / (causal_importance + harmfulness + 1e-8)
        turning_point_score = prefix_score["prefix_stability"] - p_delete_gt

        step = {
            "step_idx": step_idx,
            "step": thought,
            "replacement_step": replaced[step_idx] if step_idx < len(replaced) else "",
            "p_orig_gt": float(p_orig_gt),
            "p_delete_gt": float(p_delete_gt),
            "p_replace_gt": float(p_replace_gt),
            "delete_effect": float(delete_effect),
            "replace_effect": float(replace_effect),
            "prefix_stability": float(prefix_score["prefix_stability"]),
            "prefix_std": float(prefix_score["prefix_std"]),
            "causal_importance": float(causal_importance),
            "harmfulness": float(harmfulness),
            "faithfulness_score": float(faithfulness_score),
            "turning_point_score": float(turning_point_score),
            "delete_score": delete_score,
            "replace_score": replace_score,
            "prefix_gt_probs": prefix_score["prefix_gt_probs"],
            "prefix_num_states": prefix_score["prefix_num_states"],
        }
        if prefix_score["prefix_errors"]:
            step["prefix_errors"] = prefix_score["prefix_errors"]
        steps.append(step)

    trace_summary = summarize_trace_steps(steps)
    return {
        "trace_id": trace.get("trace_id"),
        "pred": trace.get("pred"),
        "correctness": bool(trace.get("correctness")),
        "thoughts": thoughts,
        "original_score": {
            **original_score,
            "p_gt": float(p_orig_gt),
        },
        "steps": steps,
        "trace_summary": trace_summary,
    }


def causal_calculate(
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
    replacement_mode: str = "adversarial",
    num_regen: int = 1,
    overwrite: bool = False,
    debug: bool = False,
    continue_on_error: bool = True,
    max_traces: Optional[int] = None,
    max_steps: Optional[int] = None,
    answer_field: str = "correct",
    options_field: str = "options",
    question_field: str = "question",
    **_: Any,
) -> Dict[int, Dict[str, Any]]:
    """Run causal counterfactual scoring for sampled LoT traces."""
    print(f"==> model_name: {model_name}")
    print(f"==> dataset_name: {dataset_name}")
    print(f"==> method: {method}")
    print(f"==> replacement_mode: {replacement_mode}")
    print(f"==> num_regen: {num_regen}")
    print(f"==> save_root: {save_root}")

    dataset_len = end_index
    if os.path.exists(data_path):
        try:
            dataset = load_dataset(
                dataset_name,
                data_path,
                answer_field=answer_field,
                options_field=options_field,
                question_field=question_field,
            )
            dataset_len = len(dataset)
        except Exception as exc:
            print(f"==> Warning: could not load dataset for length checks: {exc}")

    stop_index = min(end_index, dataset_len)
    pending = []
    for example_id in range(start_index, stop_index):
        out_path = causal_path(save_root, dataset_name, model_name, method, example_id)
        if not os.path.exists(out_path) or overwrite or debug:
            pending.append(example_id)

    if not pending:
        print("==> Skip: all causal files already exist")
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
    for example_id in tqdm(pending, desc="Causal examples"):
        in_path = thoughts_path(save_root, dataset_name, model_name, method, example_id)
        out_path = causal_path(save_root, dataset_name, model_name, method, example_id)
        if not os.path.exists(in_path):
            print(f"==> Thoughts file not found: {in_path}")
            continue

        trial_data = read_json(in_path)
        answers = default_answers(trial_data.get("answer_gt_short"), trial_data.get("answers", []))
        try:
            gt_idx = infer_gt_idx(
                answers=answers,
                answer_gt_short=trial_data.get("answer_gt_short"),
                answer_gt_full=trial_data.get("answer_gt_full"),
            )
        except ValueError as exc:
            print(f"==> Skip example {example_id}: {exc}")
            continue

        traces = normalize_traces(trial_data.get("trial_thoughts", []))
        if max_traces is not None:
            traces = traces[:max_traces]

        causal_data: Dict[str, Any] = {
            "dataset": trial_data.get("dataset", dataset_name),
            "model": trial_data.get("model", model_name),
            "method": trial_data.get("method", method),
            "example_id": example_id,
            "model_input": trial_data.get("model_input", ""),
            "answers": answers,
            "answer_gt_short": trial_data.get("answer_gt_short"),
            "gt_idx": gt_idx,
            "traces": [],
        }

        start_time = time.time()
        for trace in tqdm(traces, desc=f"Example {example_id} traces", leave=False):
            causal_trace = compute_trace_causal_scores(
                model=model,
                model_input=causal_data["model_input"],
                answers=answers,
                gt_idx=gt_idx,
                trace=trace,
                replacement_mode=replacement_mode,
                num_regen=max(1, int(num_regen)),
                debug=debug,
                continue_on_error=continue_on_error,
                max_steps=max_steps,
            )
            causal_data["traces"].append(causal_trace)
            if not debug:
                write_json(out_path, causal_data)

        causal_data["runtime_seconds"] = time.time() - start_time
        if not debug:
            write_json(out_path, causal_data)
            print(f"==> Saved causal file: {out_path}")
        results[example_id] = causal_data

    return results
