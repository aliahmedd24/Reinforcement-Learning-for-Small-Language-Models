"""Metrics shared between the eval loop and training-time evaluation.

Accuracy and KL-from-base are deliberately thin wrappers so they can be
called from either ``scripts/eval.sh`` or the in-loop callback in
``training/dapo_trainer.py``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from training.reward import extract_final_number


def exact_match_accuracy(
    generations: Sequence[str],
    references: Sequence[str],
) -> float:
    """Fraction of generations whose final ``#### <num>`` matches the reference."""
    if not generations:
        return 0.0
    n_correct = 0
    for gen, ref in zip(generations, references):
        pred = extract_final_number(gen)
        if pred is None:
            continue
        try:
            if float(pred) == float(ref.replace(",", "")):
                n_correct += 1
        except ValueError:
            if pred == ref.replace(",", ""):
                n_correct += 1
    return n_correct / len(generations)


@torch.no_grad()
def kl_from_base(
    policy: torch.nn.Module,
    base: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> float:
    """Mean token-level KL(policy || base) over the non-padding positions."""
    device = next(policy.parameters()).device
    ids = input_ids.to(device)
    mask = attention_mask.to(device)

    p_logits = policy(input_ids=ids, attention_mask=mask, use_cache=False).logits
    b_logits = base(input_ids=ids, attention_mask=mask, use_cache=False).logits

    p_logp = F.log_softmax(p_logits, dim=-1)
    b_logp = F.log_softmax(b_logits, dim=-1)
    kl = (p_logp.exp() * (p_logp - b_logp)).sum(dim=-1)

    valid = mask.bool()
    return float(kl[valid].mean().item()) if valid.any() else 0.0


def entropy_collapse_ratio(
    current_by_layer: dict[int, float],
    baseline_by_layer: dict[int, float],
) -> dict[int, float]:
    """Per-layer (current / baseline) entropy ratio. ``<1.0`` indicates collapse."""
    return {
        layer: current_by_layer[layer] / max(baseline_by_layer[layer], 1e-9)
        for layer in current_by_layer
        if layer in baseline_by_layer
    }


def summarize_entropy_by_layer(mean_by_layer_position: np.ndarray) -> dict[int, float]:
    """Reduce a ``[L, T]`` mean-entropy matrix to one scalar per layer."""
    return {i: float(mean_by_layer_position[i].mean()) for i in range(mean_by_layer_position.shape[0])}
