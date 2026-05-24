"""Shared CLI implementation for LoT and C-LoT."""

from __future__ import annotations

import sys
from typing import Optional

try:
    from fire import Fire
except ModuleNotFoundError:
    def _coerce_cli_value(value):
        if isinstance(value, str):
            lowered = value.lower()
            if lowered in {"true", "false"}:
                return lowered == "true"
            try:
                return int(value)
            except ValueError:
                try:
                    return float(value)
                except ValueError:
                    return value
        return value

    def Fire(component):
        kwargs = {}
        args = sys.argv[1:]
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg.startswith("--"):
                key = arg[2:].replace("-", "_")
                if idx + 1 < len(args) and not args[idx + 1].startswith("--"):
                    kwargs[key] = _coerce_cli_value(args[idx + 1])
                    idx += 2
                else:
                    kwargs[key] = True
                    idx += 1
            elif "task" not in kwargs:
                kwargs["task"] = arg
                idx += 1
            else:
                idx += 1
        return component(**kwargs)

def main(
    task: str = "all",
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct-Lite",
    port: int = 8000,
    dataset_name: str = "dummy",
    data_path: str = "./lot/data/dummy.jsonl",
    method: str = "cot",
    num_samples: int = 5,
    start_index: int = 0,
    end_index: int = 4,
    prompt_file: Optional[str] = None,
    max_tokens: int = 2048,
    plot_type: str = "method",
    save_root: str = "demo_data",
    output_dir: str = "figures/landscape",
    local: bool = False,
    local_api_key: str = "token-abc123",
    options_field: str = "options",
    question_field: str = "question",
    replacement_mode: str = "adversarial",
    num_regen: int = 1,
    repair_threshold: float = 0.05,
    overwrite: bool = False,
    debug: bool = False,
    **kwargs,
) -> bool:
    """Run original LoT tasks or the C-LoT causal pipeline."""
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Landscape of Thoughts / C-LoT\n")
        print("Usage: lot [OPTIONS] [ARGS]...\n")
        print("Options:")
        print("  --task TEXT               sample, calculate, plot, all, causal, causal_plot, repair, evaluate, all_causal")
        print("  --model_name TEXT         Name of the model to use")
        print("  --port INTEGER            Port for the API server")
        print("  --dataset_name TEXT       Name of the dataset to use")
        print("  --data_path TEXT          Path to the dataset file")
        print("  --method TEXT             Reasoning method (cot, standard, tot, mcts)")
        print("  --num_samples INTEGER     Number of samples per example")
        print("  --start_index INTEGER     First example index")
        print("  --end_index INTEGER       End example index (exclusive)")
        print("  --prompt_file TEXT        Path to a prompt file")
        print("  --max_tokens INTEGER      Maximum tokens for model responses")
        print("  --plot_type TEXT          Plot type (method, model)")
        print("  --save_root TEXT          Root directory to save results")
        print("  --output_dir TEXT         Directory for output figures")
        print("  --local                   Use local OpenAI-compatible server")
        print("  --local_api_key TEXT      API key for local server")
        print("  --replacement_mode TEXT   Causal replacement mode")
        print("  --num_regen INTEGER       Prefix regeneration count")
        print("  --repair_threshold FLOAT  Harmfulness threshold for repair")
        print("  --overwrite               Recompute existing output files")
        print("  --debug                   Use debug scoring where supported")
        return True

    valid_tasks = {
        "sample",
        "calculate",
        "plot",
        "all",
        "causal",
        "causal_plot",
        "repair",
        "evaluate",
        "all_causal",
    }
    if task not in valid_tasks:
        raise ValueError(f"Invalid task: {task}. Must be one of {sorted(valid_tasks)}")

    print("RECEIVED ARGUMENTS:")
    for key, value in {
        "task": task,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "data_path": data_path,
        "method": method,
        "num_samples": num_samples,
        "start_index": start_index,
        "end_index": end_index,
        "save_root": save_root,
        "replacement_mode": replacement_mode,
        "num_regen": num_regen,
        "repair_threshold": repair_threshold,
        "overwrite": overwrite,
        "debug": debug,
    }.items():
        print(f"==> {key}: {value}")
    if kwargs:
        print("==> Additional arguments:")
        for key, value in kwargs.items():
            print(f"====> {key}: {value}")

    common_kwargs = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "data_path": data_path,
        "method": method,
        "start_index": start_index,
        "end_index": end_index,
        "save_root": save_root,
        "local": local,
        "local_api_key": local_api_key,
        "overwrite": overwrite,
        "debug": debug,
    }
    common_kwargs.update(kwargs)

    run_sample = task in {"sample", "all", "all_causal"}
    run_calculate = task in {"calculate", "all", "all_causal"}
    run_plot = task in {"plot", "all"}
    run_causal = task in {"causal", "all_causal"}
    run_causal_plot = task in {"causal_plot", "all_causal"}
    run_repair = task in {"repair", "all_causal"}
    run_evaluate = task in {"evaluate", "all_causal"}

    if run_sample:
        from .sample import sample

        print("=" * 50)
        print("RUNNING SAMPLING TASK")
        print("=" * 50)
        sample_kwargs = common_kwargs.copy()
        sample_kwargs.update(
            {
                "port": port,
                "num_samples": num_samples,
                "prompt_file": prompt_file,
                "max_tokens": max_tokens,
                "options_field": options_field,
                "question_field": question_field,
            }
        )
        sample(**sample_kwargs)

    if run_calculate:
        from .calculate import calculate

        print("=" * 50)
        print("RUNNING CALCULATION TASK")
        print("=" * 50)
        calculate_kwargs = common_kwargs.copy()
        calculate_kwargs.update(
            {
                "port": port,
                "max_tokens": max_tokens,
                "options_field": options_field,
                "question_field": question_field,
            }
        )
        calculate(**calculate_kwargs)

    if run_plot:
        from .visualization import plot

        print("=" * 50)
        print("RUNNING PLOTTING TASK")
        print("=" * 50)
        plot(
            model_name=model_name.split("/")[-1] if "/" in model_name else model_name,
            dataset_name=dataset_name,
            method=method,
            plot_type=plot_type,
            save_root=save_root,
            output_dir=output_dir,
        )

    if run_causal:
        from .causal_calculate import causal_calculate

        print("=" * 50)
        print("RUNNING CAUSAL SCORING TASK")
        print("=" * 50)
        causal_kwargs = common_kwargs.copy()
        causal_kwargs.update(
            {
                "port": port,
                "max_tokens": max_tokens,
                "answer_field": kwargs.get("answer_field", "correct"),
                "options_field": options_field,
                "question_field": question_field,
                "replacement_mode": replacement_mode,
                "num_regen": num_regen,
            }
        )
        causal_calculate(**causal_kwargs)

    if run_causal_plot:
        from .causal_visualization import causal_plot

        print("=" * 50)
        print("RUNNING CAUSAL PLOTTING TASK")
        print("=" * 50)
        causal_plot(
            model_name=model_name,
            dataset_name=dataset_name,
            method=method,
            plot_type=plot_type,
            save_root=save_root,
            output_dir=output_dir,
            start_index=start_index,
            end_index=end_index,
            include_lot_landscape=True,
            overwrite=overwrite,
            debug=debug,
        )

    if run_repair:
        from .causal_repair import causal_repair

        print("=" * 50)
        print("RUNNING CAUSAL REPAIR TASK")
        print("=" * 50)
        repair_kwargs = common_kwargs.copy()
        repair_kwargs.update(
            {
                "port": port,
                "max_tokens": max_tokens,
                "answer_field": kwargs.get("answer_field", "correct"),
                "options_field": options_field,
                "question_field": question_field,
                "repair_threshold": repair_threshold,
            }
        )
        causal_repair(**repair_kwargs)

    if run_evaluate:
        from .causal_evaluate import causal_evaluate

        print("=" * 50)
        print("RUNNING CAUSAL EVALUATION TASK")
        print("=" * 50)
        causal_evaluate(
            model_name=model_name,
            dataset_name=dataset_name,
            method=method,
            start_index=start_index,
            end_index=end_index,
            save_root=save_root,
            overwrite=True,
            debug=debug,
        )

    print("=" * 50)
    print("ALL TASKS COMPLETED")
    print("=" * 50)
    return True


def cli() -> None:
    Fire(main)
