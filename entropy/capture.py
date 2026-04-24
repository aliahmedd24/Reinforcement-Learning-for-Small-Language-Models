"""Per-token entropy from raw post-softmax attention weights.

H_t^(l,h) = -Σ_j [ A_tj * log(A_tj + eps) ]

This file computes entropy only — capture of the attention tensor itself
happens in ``model/hooks.py``. See CLAUDE.md §3.3 and §7.
"""

from __future__ import annotations

import torch

_DEFAULT_EPS = 1e-9


def compute_token_entropy(
    attention_weights: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
    eps: float = _DEFAULT_EPS,
) -> torch.Tensor:
    """Entropy per (batch, head, query-position) from attention weights.

    ``attention_weights`` has shape ``[B, H, T, T]`` — the post-softmax weight
    from each query position to every key position. ``padding_mask`` follows
    the HuggingFace attention-mask convention: ``1`` (or ``True``) marks real
    tokens, ``0`` (or ``False``) marks padding. Padding queries are marked
    ``NaN`` in the output (CLAUDE.md §7.3); their entropy is otherwise
    artificially zero and would skew aggregation.

    Returns a detached tensor of shape ``[B, H, T]`` on the input device.
    """
    if attention_weights.dim() != 4:
        raise ValueError(
            f"expected [B, H, T, T] attention tensor, got shape "
            f"{tuple(attention_weights.shape)}"
        )

    weights = attention_weights.detach().float()
    log_w = torch.log(weights + eps)
    entropy = -(weights * log_w).sum(dim=-1)

    if padding_mask is not None:
        mask = padding_mask.to(device=entropy.device, dtype=torch.bool)
        if mask.dim() == 2:
            mask = mask.unsqueeze(1).expand_as(entropy)
        entropy = torch.where(
            mask, entropy, torch.full_like(entropy, float("nan"))
        )

    return entropy.detach()
