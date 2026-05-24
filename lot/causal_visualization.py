"""Visualization utilities for C-LoT causal scores."""

from __future__ import annotations

import os
import pickle as pkl
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from sklearn.manifold import TSNE
from tqdm import tqdm

from .calculate import normalize_trace
from .causal.io import causal_dir, iter_json_files, model_short_name, read_json, thoughts_path
from .visualization import plot as lot_plot


def _safe_write_figure(fig: go.Figure, path: str, width: int = 1100, height: int = 650) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        pio.write_image(fig, path, width=width, height=height, scale=2)
        return path
    except Exception as exc:
        html_path = os.path.splitext(path)[0] + ".html"
        fig.write_html(html_path)
        print(f"==> Could not write PNG ({exc}); saved HTML instead: {html_path}")
        return html_path


def _metric_series(trace: Dict[str, Any], metric: str) -> tuple[List[int], List[float]]:
    steps = trace.get("steps", [])
    return (
        [int(step.get("step_idx", idx)) for idx, step in enumerate(steps)],
        [float(step.get(metric, 0.0)) for step in steps],
    )


def draw_causal_trace_plot(causal_data: Dict[str, Any]) -> go.Figure:
    """Draw per-step causal importance, harmfulness, and faithfulness."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Causal importance", "Harmfulness", "Faithfulness score"),
    )
    colors = ["#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#ea580c", "#0891b2"]
    metrics = [
        ("causal_importance", 1),
        ("harmfulness", 2),
        ("faithfulness_score", 3),
    ]
    for trace_idx, trace in enumerate(causal_data.get("traces", [])):
        color = colors[trace_idx % len(colors)]
        trace_name = f"Trace {trace.get('trace_id', trace_idx)}"
        for metric, row in metrics:
            x, y = _metric_series(trace, metric)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    name=trace_name if row == 1 else None,
                    legendgroup=trace_name,
                    showlegend=row == 1,
                    marker=dict(size=7, color=color),
                    line=dict(color=color, width=1.8),
                    hovertemplate=(
                        f"{trace_name}<br>step=%{{x}}<br>{metric}=%{{y:.4f}}<extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )

    fig.update_xaxes(title_text="Step index", row=3, col=1)
    fig.update_yaxes(range=[0, 1], row=3, col=1)
    fig.update_layout(
        title=(
            f"C-LoT causal scores: example {causal_data.get('example_id')} "
            f"({causal_data.get('dataset')}, {causal_data.get('method')})"
        ),
        template="plotly_white",
        height=750,
        width=1100,
    )
    return fig


def _load_distance_matrix(
    save_root: str,
    dataset_name: str,
    model_name: str,
    method: str,
    example_id: int,
) -> Optional[np.ndarray]:
    short = model_short_name(model_name)
    path = os.path.join(
        save_root,
        dataset_name,
        "distance_matrix",
        f"{short}--{method}--{dataset_name}--{example_id}.pkl",
    )
    if not os.path.exists(path):
        return None
    with open(path, "rb") as file:
        return pkl.load(file)


def draw_causal_landscape_overlay(
    causal_data: Dict[str, Any],
    save_root: str,
    model_name: str,
    method: str,
) -> Optional[go.Figure]:
    """Overlay causal scores on a per-example LoT 2D projection."""
    dataset_name = str(causal_data.get("dataset"))
    example_id = int(causal_data.get("example_id"))
    distance_matrix = _load_distance_matrix(save_root, dataset_name, model_name, method, example_id)
    if distance_matrix is None:
        return None

    thoughts_file = thoughts_path(save_root, dataset_name, model_name, method, example_id)
    if not os.path.exists(thoughts_file):
        return None

    thoughts_data = read_json(thoughts_file)
    traces = [normalize_trace(trace, idx) for idx, trace in enumerate(thoughts_data.get("trial_thoughts", []))]
    lengths = [len(trace["thoughts"]) for trace in traces]
    num_thoughts = sum(lengths)
    if num_thoughts < 2:
        return None

    matrix = np.asarray(distance_matrix[:num_thoughts, 1:], dtype=float)
    row_sums = np.linalg.norm(matrix, axis=1, ord=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix = matrix / row_sums
    perplexity = max(1, min(10, num_thoughts - 1))
    coords = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(matrix)

    fig = go.Figure()
    offset = 0
    max_importance = max(
        [
            float(step.get("causal_importance", 0.0))
            for trace in causal_data.get("traces", [])
            for step in trace.get("steps", [])
        ]
        or [1.0]
    )
    max_importance = max(max_importance, 1e-8)

    for trace_idx, (trace, length) in enumerate(zip(causal_data.get("traces", []), lengths)):
        raw_trace_coords = coords[offset : offset + length]
        steps = trace.get("steps", [])
        plot_len = min(len(raw_trace_coords), len(steps))
        if plot_len == 0:
            offset += length
            continue
        trace_coords = raw_trace_coords[:plot_len]
        steps = steps[:plot_len]
        sizes = [8 + 34 * float(step.get("causal_importance", 0.0)) / max_importance for step in steps]
        harmfulness = [float(step.get("harmfulness", 0.0)) for step in steps]
        step_text = [step.get("step", "") for step in steps]

        fig.add_trace(
            go.Scatter(
                x=trace_coords[:, 0],
                y=trace_coords[:, 1],
                mode="lines+markers",
                name=f"Trace {trace.get('trace_id', trace_idx)}",
                marker=dict(
                    size=sizes,
                    color=harmfulness,
                    colorscale="Reds",
                    cmin=0,
                    showscale=trace_idx == 0,
                    colorbar=dict(title="Harmfulness") if trace_idx == 0 else None,
                    line=dict(color="red", width=1),
                ),
                customdata=np.array(step_text, dtype=object),
                hovertemplate="step=%{pointNumber}<br>harm=%{marker.color:.4f}<br>%{customdata}<extra></extra>",
            )
        )

        summary = trace.get("trace_summary", {})
        marker_specs = [
            ("turning_step", "star", "#f59e0b", "Turning"),
            ("harmful_step", "x", "#dc2626", "Harmful"),
        ]
        for key, symbol, color, label in marker_specs:
            step_idx = summary.get(key)
            if step_idx is None or step_idx >= len(trace_coords):
                continue
            fig.add_trace(
                go.Scatter(
                    x=[trace_coords[int(step_idx), 0]],
                    y=[trace_coords[int(step_idx), 1]],
                    mode="markers",
                    name=f"{label} T{trace.get('trace_id', trace_idx)}",
                    marker=dict(symbol=symbol, size=18, color=color, line=dict(width=1, color="black")),
                    hovertemplate=f"{label} step {step_idx}<extra></extra>",
                )
            )

        offset += length

    fig.update_layout(
        title=f"C-LoT overlay: example {example_id}",
        template="plotly_white",
        xaxis_title="LoT t-SNE 1",
        yaxis_title="LoT t-SNE 2",
        height=700,
        width=950,
    )
    return fig


def causal_plot(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct-Lite",
    dataset_name: str = "aqua",
    method: str = "cot",
    plot_type: str = "method",
    save_root: str = "exp-data",
    output_dir: str = "figures/clot",
    start_index: int = 0,
    end_index: int = 2,
    include_lot_landscape: bool = True,
    overwrite: bool = False,
    debug: bool = False,
    **_: Any,
) -> bool:
    """Create C-LoT causal plots and, optionally, the original LoT plot."""
    short = model_short_name(model_name)
    if include_lot_landscape:
        try:
            lot_plot(
                model_name=short,
                dataset_name=dataset_name,
                method=method,
                plot_type=plot_type,
                save_root=save_root,
                output_dir=output_dir,
            )
        except Exception as exc:
            print(f"==> Warning: original LoT plot skipped: {exc}")

    files = iter_json_files(
        directory=causal_dir(save_root, dataset_name),
        suffix=".causal.json",
        model_name=model_name,
        method=method,
        dataset_name=dataset_name,
    )

    def in_range(path: str) -> bool:
        idx = int(os.path.basename(path).split("--")[-1].split(".")[0])
        return start_index <= idx < end_index

    files = [path for path in files if in_range(path)]
    if not files:
        print("==> No causal files found for plotting")
        return False

    os.makedirs(output_dir, exist_ok=True)
    for path in tqdm(files, desc="Causal plots"):
        causal_data = read_json(path)
        example_id = int(causal_data.get("example_id"))
        prefix = f"{short}--{method}--{dataset_name}--{example_id}"

        trace_png = os.path.join(output_dir, f"{prefix}--causal_scores.png")
        if overwrite or debug or not os.path.exists(trace_png):
            _safe_write_figure(draw_causal_trace_plot(causal_data), trace_png)

        overlay_png = os.path.join(output_dir, f"{prefix}--causal_overlay.png")
        if overwrite or debug or not os.path.exists(overlay_png):
            overlay = draw_causal_landscape_overlay(
                causal_data=causal_data,
                save_root=save_root,
                model_name=model_name,
                method=method,
            )
            if overlay is not None:
                _safe_write_figure(overlay, overlay_png, width=950, height=700)

    print(f"==> Saved C-LoT figures under: {output_dir}")
    return True
