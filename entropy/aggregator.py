"""Snapshot-level aggregation of per-token entropy.

At each scheduled step (``entropy_capture_every``) we run a fixed held-out
probe set through the model, read the captured attention tensors out of the
module-level hook buffer, compute per-token entropy, and flatten everything
into a long-form DataFrame suitable for Parquet export.
"""

from __future__ import annotations

import logging
from typing import Sequence

import pandas as pd
import torch

from configs import EntropyConfig
from data.dataset import ReasoningExample, format_chat_prompt
from entropy.capture import compute_token_entropy
from model.hooks import capture_context, get_captured_attentions

log = logging.getLogger(__name__)

SNAPSHOT_COLUMNS = [
    "step",
    "layer_idx",
    "head_idx",
    "token_position",
    "mean_entropy",
    "std_entropy",
    "min_entropy",
]


def _encode_probe_batch(
    tokenizer,
    probe: Sequence[ReasoningExample],
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Tokenize a batch of probe prompts with Qwen chat template + padding."""
    texts = [format_chat_prompt(tokenizer, ex.prompt) for ex in probe]
    batch = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    return {k: v.to(device) for k, v in batch.items()}


def _layer_frame(
    step: int,
    layer_idx: int,
    entropy: torch.Tensor,
) -> pd.DataFrame:
    """Reduce a ``[B, H, T]`` entropy tensor to a ``[H * T]`` long-form frame."""
    mean_e = torch.nanmean(entropy, dim=0)
    std_e = _nanstd(entropy, dim=0)
    min_e, _ = _nanmin(entropy, dim=0)

    n_heads, n_pos = mean_e.shape
    head_idx = torch.arange(n_heads).repeat_interleave(n_pos)
    token_pos = torch.arange(n_pos).repeat(n_heads)

    return pd.DataFrame(
        {
            "step": step,
            "layer_idx": layer_idx,
            "head_idx": head_idx.numpy(),
            "token_position": token_pos.numpy(),
            "mean_entropy": mean_e.flatten().cpu().numpy(),
            "std_entropy": std_e.flatten().cpu().numpy(),
            "min_entropy": min_e.flatten().cpu().numpy(),
        }
    )


def _nanstd(x: torch.Tensor, dim: int) -> torch.Tensor:
    """NaN-aware std along ``dim`` with unbiased=False to avoid empty-slice traps."""
    mean = torch.nanmean(x, dim=dim, keepdim=True)
    diff = (x - mean) ** 2
    return torch.sqrt(torch.nanmean(diff, dim=dim))


def _nanmin(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-aware min along ``dim``: NaNs are replaced by +inf before reduction."""
    clean = torch.where(torch.isnan(x), torch.full_like(x, float("inf")), x)
    return clean.min(dim=dim)


@torch.no_grad()
def capture_entropy_snapshot(
    model,
    tokenizer,
    probe_dataset: Sequence[ReasoningExample],
    step: int,
    config: EntropyConfig,
) -> pd.DataFrame:
    """Run the probe set through the model and return a long-form entropy frame.

    Columns: ``step, layer_idx, head_idx, token_position, mean_entropy,
    std_entropy, min_entropy``. Aggregation is over the batch axis; heads and
    token positions are preserved (CLAUDE.md §7.4).

    The pass micro-batches by ``config.probe_batch_size`` because each layer's
    ``[B, H, T, T]`` attention tensor scales as B·T². On 8GB cards we need
    B ≤ 2 at T = 192 to fit alongside the model.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    per_layer_entropy: dict[int, list[torch.Tensor]] = {}
    bs = max(1, int(config.probe_batch_size))
    try:
        for start in range(0, len(probe_dataset), bs):
            chunk = probe_dataset[start : start + bs]
            batch = _encode_probe_batch(
                tokenizer, chunk, config.max_token_positions, device
            )
            pad_mask = batch["attention_mask"].bool() if config.mask_padding else None

            with capture_context(model):
                model(**batch, use_cache=False)
                captured = get_captured_attentions()

            if not captured:
                raise RuntimeError(
                    "no attention tensors captured — check hook registration "
                    "and that attn_implementation='eager' is set"
                )

            for layer_idx, attn in captured.items():
                e = compute_token_entropy(attn, pad_mask, eps=config.epsilon)
                if e.shape[-1] > config.max_token_positions:
                    e = e[..., : config.max_token_positions]
                per_layer_entropy.setdefault(layer_idx, []).append(e.cpu())

            del captured, batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if was_training:
            model.train()

    frames: list[pd.DataFrame] = []
    for layer_idx in sorted(per_layer_entropy):
        # Pad the seq dim so chunks of varying length can stack on dim 0.
        chunks = per_layer_entropy[layer_idx]
        max_t = max(c.shape[-1] for c in chunks)
        padded = []
        for c in chunks:
            if c.shape[-1] < max_t:
                pad = torch.full(
                    c.shape[:-1] + (max_t - c.shape[-1],),
                    float("nan"),
                    dtype=c.dtype,
                )
                c = torch.cat([c, pad], dim=-1)
            padded.append(c)
        stacked = torch.cat(padded, dim=0)
        frames.append(_layer_frame(step, layer_idx, stacked))

    return pd.concat(frames, ignore_index=True)
