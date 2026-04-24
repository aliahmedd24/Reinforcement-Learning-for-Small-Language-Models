"""Reward functions for DAPO rollouts.

All rewards must fall in ``[0.0, 1.0]`` (CLAUDE.md §4 contract). The
``combined`` reward is a simple 0.5/0.5 mix of exact match on the final
numeric answer and a format bonus for a ``#### <answer>`` delimiter.
"""

from __future__ import annotations

import re
from typing import Literal

RewardType = Literal["exact_match", "format", "combined"]

_FINAL_ANSWER_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
_FORMAT_ANSWER_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")


def extract_final_number(text: str) -> str | None:
    """Return the last ``#### <number>`` match in ``text`` or None."""
    matches = list(_FINAL_ANSWER_RE.finditer(text))
    if not matches:
        return None
    return matches[-1].group(1).replace(",", "").strip()


def _exact_match(generated: str, reference: str) -> float:
    """1.0 if the generated final number equals the reference, else 0.0."""
    pred = extract_final_number(generated)
    if pred is None:
        return 0.0
    ref = reference.replace(",", "").strip()
    try:
        return 1.0 if float(pred) == float(ref) else 0.0
    except ValueError:
        return 1.0 if pred == ref else 0.0


def _format_reward(generated: str) -> float:
    """1.0 if the generation contains a well-formed ``#### <number>`` line."""
    return 1.0 if _FORMAT_ANSWER_RE.search(generated) else 0.0


def compute_reward(
    generated: str,
    reference: str,
    reward_type: RewardType = "exact_match",
) -> float:
    """Dispatch to the configured reward function. Returns a float in [0, 1]."""
    if reward_type == "exact_match":
        return _exact_match(generated, reference)
    if reward_type == "format":
        return _format_reward(generated)
    if reward_type == "combined":
        em = _exact_match(generated, reference)
        fmt = _format_reward(generated)
        return 0.5 * em + 0.5 * fmt
    raise ValueError(f"unknown reward_type: {reward_type!r}")
