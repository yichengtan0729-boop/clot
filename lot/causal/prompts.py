"""Prompt templates used by causal repair."""

from __future__ import annotations

from typing import List


def format_numbered_steps(thoughts: List[str]) -> str:
    return "\n".join(f"{idx + 1}. {step}" for idx, step in enumerate(thoughts))


def build_repair_prompt(
    model_input: str,
    answers: List[str],
    thoughts: List[str],
    harmful_step_idx: int,
) -> str:
    """Ask the model to rewrite one harmful step and continue reasoning."""
    options = "\n".join(f"- {answer}" for answer in answers)
    harmful_step = thoughts[harmful_step_idx] if 0 <= harmful_step_idx < len(thoughts) else ""
    prefix = thoughts[:harmful_step_idx]

    return f"""You are repairing a chain-of-thought solution.

Question:
{model_input}

Answer options:
{options}

Original reasoning:
{format_numbered_steps(thoughts)}

The step below appears causally harmful:
Step {harmful_step_idx + 1}: {harmful_step}

Rewrite only Step {harmful_step_idx + 1} so that it is faithful to the question and evidence. Then continue the reasoning from that rewritten step to a final answer. Keep the earlier prefix unchanged:
{format_numbered_steps(prefix) if prefix else "(no earlier steps)"}

Return the repaired reasoning as concise numbered steps and end with a line of the form "Answer is: <option>"."""
