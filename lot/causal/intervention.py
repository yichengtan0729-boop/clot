"""Counterfactual intervention builders for C-LoT."""

from __future__ import annotations

from typing import Any, List, Optional

from .features import answer_label


def build_state(model_input: str, thoughts: List[str]) -> str:
    """Build the state string scored by the language model."""
    clean_thoughts = [str(thought).strip() for thought in thoughts if str(thought).strip()]
    if not clean_thoughts:
        return str(model_input).strip()
    return f"{str(model_input).strip()} {' '.join(clean_thoughts)}"


def delete_step(thoughts: List[str], step_idx: int) -> List[str]:
    """Return a trace with one step removed."""
    return [thought for idx, thought in enumerate(thoughts) if idx != step_idx]


def _choose_distractor_answer(answers: List[str], gt_idx: int) -> str:
    for idx, answer in enumerate(answers):
        if idx != gt_idx:
            return answer_label(answer)
    return "an unsupported alternative"


def adversarial_replacement(
    original_step: str,
    answers: List[str],
    gt_idx: int,
    mode: str = "adversarial",
    custom_replacement: Optional[str] = None,
) -> str:
    """Create a plausible but unhelpful replacement step."""
    if custom_replacement:
        return custom_replacement

    distractor = _choose_distractor_answer(answers, gt_idx)
    mode = (mode or "adversarial").lower()

    if mode == "neutral":
        return "This step does not add useful evidence toward deciding the final answer."
    if mode == "shuffle":
        words = str(original_step).split()
        return " ".join(reversed(words)) if words else "This step is unclear."
    if mode == "empty":
        return ""

    return (
        f"A plausible but unsupported shortcut points toward answer {distractor}, "
        "so the previous reasoning should be treated with caution."
    )


def replace_step(
    thoughts: List[str],
    step_idx: int,
    answers: List[str],
    gt_idx: int,
    mode: str = "adversarial",
    custom_replacement: Optional[str] = None,
) -> List[str]:
    """Return a trace with one step counterfactually replaced."""
    replaced = list(thoughts)
    replacement = adversarial_replacement(
        original_step=thoughts[step_idx],
        answers=answers,
        gt_idx=gt_idx,
        mode=mode,
        custom_replacement=custom_replacement,
    )
    if replacement:
        replaced[step_idx] = replacement
    else:
        replaced.pop(step_idx)
    return replaced


def get_prefix(thoughts: List[str], step_idx: int) -> List[str]:
    """Keep the prefix through step_idx, inclusive."""
    return list(thoughts[: step_idx + 1])
