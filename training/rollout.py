"""Custom rollout generation for DAPO.

CLAUDE.md §10 explicitly forbids ``model.generate()`` inside the training loop,
so this module implements autoregressive sampling with temperature + top-p
nucleus filtering. Each call returns, per rollout, the concatenated token ids
and the per-token log-probs **under the policy that generated them** — which
becomes ``old_logprob`` in the importance ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from data.dataset import ReasoningExample, format_chat_prompt


@dataclass
class Rollout:
    """One completion sampled from the policy for a single prompt."""

    prompt: str
    reference_answer: str
    prompt_ids: torch.Tensor       # [T_prompt]
    response_ids: torch.Tensor     # [T_response]
    old_logprobs: torch.Tensor     # [T_response] — log π_old(a_t | s_t)
    response_text: str


@dataclass
class RolloutGroup:
    """The G rollouts produced from a single prompt. Advantages normalize here."""

    prompt: str
    reference_answer: str
    rollouts: list[Rollout]


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Zero out logits outside the top-p nucleus per row. Returns modified copy."""
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = probs.cumsum(dim=-1)
    mask = cum - probs > top_p
    sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(-1, sorted_idx, sorted_logits)
    return out


@torch.no_grad()
def sample_one(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_token_id: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one completion from ``input_ids``. Returns (response_ids, logprobs)."""
    device = input_ids.device
    response_ids: list[torch.Tensor] = []
    response_logprobs: list[torch.Tensor] = []

    past = None
    cur_ids = input_ids
    cur_mask = attention_mask

    for _ in range(max_new_tokens):
        out = model(
            input_ids=cur_ids,
            attention_mask=cur_mask,
            past_key_values=past,
            use_cache=True,
        )
        logits = out.logits[:, -1, :] / max(temperature, 1e-6)
        logits = _top_p_filter(logits, top_p)
        probs = torch.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)  # [B=1, 1]
        # Squeeze both batch and step dims to get a 0-d scalar id and logprob.
        scalar_tok = next_tok.view(-1)[0]
        scalar_logp = torch.log(
            probs.gather(-1, next_tok).view(-1)[0] + 1e-12
        )

        response_ids.append(scalar_tok)
        response_logprobs.append(scalar_logp)

        past = out.past_key_values
        cur_ids = next_tok
        cur_mask = torch.cat(
            [cur_mask, torch.ones_like(next_tok, device=device)], dim=-1
        )

        if scalar_tok.item() == eos_token_id:
            break

    if not response_ids:
        return (
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
        )
    return (
        torch.stack(response_ids, dim=0),
        torch.stack(response_logprobs, dim=0).float(),
    )


def generate_rollout_groups(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompts: Sequence[ReasoningExample],
    rollouts_per_prompt: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_prompt_length: int = 512,
) -> list[RolloutGroup]:
    """Generate ``G`` rollouts per prompt. One group per input prompt.

    Each rollout carries the per-token log-prob under the sampling policy;
    that becomes ``old_logprob`` in the DAPO ratio. New log-probs are
    recomputed inside the loss with a fresh forward pass.
    """
    device = next(model.parameters()).device
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id or eos

    was_training = model.training
    model.eval()
    groups: list[RolloutGroup] = []
    try:
        for example in prompts:
            chat_prompt = format_chat_prompt(tokenizer, example.prompt)
            enc = tokenizer(
                chat_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_prompt_length,
            ).to(device)
            prompt_ids = enc["input_ids"][0]
            attn_mask = enc["attention_mask"]

            rollouts: list[Rollout] = []
            for _ in range(rollouts_per_prompt):
                resp_ids, old_lp = sample_one(
                    model=model,
                    input_ids=enc["input_ids"],
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    eos_token_id=eos,
                    pad_token_id=pad,
                )
                response_text = tokenizer.decode(
                    resp_ids.tolist(), skip_special_tokens=True
                )
                rollouts.append(
                    Rollout(
                        prompt=example.prompt,
                        reference_answer=example.answer,
                        prompt_ids=prompt_ids.detach().cpu(),
                        response_ids=resp_ids.detach().cpu(),
                        old_logprobs=old_lp.detach().cpu(),
                        response_text=response_text,
                    )
                )
            groups.append(
                RolloutGroup(
                    prompt=example.prompt,
                    reference_answer=example.answer,
                    rollouts=rollouts,
                )
            )
    finally:
        if was_training:
            model.train()
    return groups
