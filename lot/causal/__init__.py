"""C-LoT: causal faithfulness extensions for Landscape of Thoughts."""

from .features import (
    answer_label,
    infer_gt_idx,
    normalize_trace,
    summarize_trace_steps,
)
from .intervention import (
    build_state,
    delete_step,
    get_prefix,
    replace_step,
)
from .scoring import (
    get_gt_probability,
    score_answer_distribution,
    softmax_negative_perplexity,
)

__all__ = [
    "answer_label",
    "build_state",
    "delete_step",
    "get_gt_probability",
    "get_prefix",
    "infer_gt_idx",
    "normalize_trace",
    "replace_step",
    "score_answer_distribution",
    "softmax_negative_perplexity",
    "summarize_trace_steps",
]
