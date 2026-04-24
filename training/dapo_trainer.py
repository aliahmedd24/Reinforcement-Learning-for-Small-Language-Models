"""DAPO training loop: loss, optimizer step, W&B logging, entropy snapshots.

The loss has three non-negotiable pieces (CLAUDE.md §3.1):

1. Asymmetric importance-ratio clipping (``clip_low != clip_high``).
2. An explicit entropy bonus on the policy output distribution (not attention).
3. A dynamic-sampling filter that drops prompt groups whose rollouts all earn
   the same reward.

Advantages are token-level and normalized within each prompt group, never
across the batch (CLAUDE.md §3.2). We compute the KL penalty token-level only
when ``kl_coeff > 0``; otherwise the reference model is never loaded.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer

from configs import EntropyConfig, TrainConfig
from data.dataset import ReasoningExample, sample_probe_set
from entropy.aggregator import capture_entropy_snapshot
from entropy.export import log_snapshot_to_wandb, save_snapshot
from training.reward import compute_reward
from training.rollout import Rollout, RolloutGroup, generate_rollout_groups

log = logging.getLogger(__name__)

EvalFn = Callable[[torch.nn.Module, int], dict[str, float]]


@dataclass
class _LossParts:
    """Intermediate pieces logged to W&B per optimizer step."""

    total: torch.Tensor
    policy: torch.Tensor
    entropy_bonus: torch.Tensor
    kl_penalty: torch.Tensor
    n_tokens: int


def _build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> Optimizer:
    """AdamW by default; bnb's paged_adamw_8bit when configured (8GB-friendly)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optim == "paged_adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.PagedAdamW8bit(params, lr=cfg.learning_rate)
    return AdamW(params, lr=cfg.learning_rate)


def set_global_seeds(seed: int) -> None:
    """Seed every RNG that affects training reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _group_rewards(group: RolloutGroup, reward_type: str) -> np.ndarray:
    return np.array(
        [
            compute_reward(r.response_text, group.reference_answer, reward_type)
            for r in group.rollouts
        ],
        dtype=np.float32,
    )


def _normalize_advantages(rewards: np.ndarray) -> np.ndarray:
    """Within-group standardization. Broadcast to tokens by the caller."""
    mean = rewards.mean()
    std = rewards.std() + 1e-8
    return (rewards - mean) / std


def _recompute_logprobs_and_entropy(
    model: torch.nn.Module,
    rollout: Rollout,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-score a rollout under the current policy.

    Returns ``(new_logprobs, token_entropies)``, both shape ``[T_response]``.
    Uses teacher forcing: the full sequence ``prompt + response`` is fed once
    and logits are gathered at the positions that predicted each response
    token.
    """
    full_ids = torch.cat([rollout.prompt_ids, rollout.response_ids]).to(device)
    ids = full_ids.unsqueeze(0)
    attn = torch.ones_like(ids)

    out = model(input_ids=ids, attention_mask=attn, use_cache=False)
    logits = out.logits[0]  # [T_total, V]

    t_prompt = rollout.prompt_ids.numel()
    t_resp = rollout.response_ids.numel()

    target_positions = torch.arange(t_prompt - 1, t_prompt - 1 + t_resp, device=device)
    gathered = logits.index_select(0, target_positions)  # [T_resp, V]
    logprobs_all = F.log_softmax(gathered, dim=-1)
    targets = rollout.response_ids.to(device)
    new_logprobs = logprobs_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    probs = logprobs_all.exp()
    token_entropy = -(probs * logprobs_all).sum(dim=-1)

    return new_logprobs, token_entropy


def _compute_group_loss(
    model: torch.nn.Module,
    group: RolloutGroup,
    advantages_per_rollout: np.ndarray,
    cfg: TrainConfig,
    device: torch.device,
    ref_model: torch.nn.Module | None,
) -> _LossParts:
    """Compute DAPO policy + entropy (+ optional KL) contribution for one group."""
    policy_terms: list[torch.Tensor] = []
    entropy_terms: list[torch.Tensor] = []
    kl_terms: list[torch.Tensor] = []
    total_tokens = 0

    for rollout, adv in zip(group.rollouts, advantages_per_rollout):
        if rollout.response_ids.numel() == 0:
            continue

        new_lp, tok_H = _recompute_logprobs_and_entropy(model, rollout, device)
        old_lp = rollout.old_logprobs.to(device)

        log_ratio = new_lp - old_lp
        ratio = torch.exp(log_ratio)
        adv_t = torch.full_like(ratio, float(adv))

        clipped = torch.clamp(ratio, 1.0 - cfg.clip_low, 1.0 + cfg.clip_high)
        loss_unclipped = ratio * adv_t
        loss_clipped = clipped * adv_t
        policy_loss = -torch.min(loss_unclipped, loss_clipped).mean()

        policy_terms.append(policy_loss)
        entropy_terms.append(tok_H.mean())
        total_tokens += int(rollout.response_ids.numel())

        if ref_model is not None and cfg.kl_coeff > 0.0:
            with torch.no_grad():
                ref_lp, _ = _recompute_logprobs_and_entropy(ref_model, rollout, device)
            kl_terms.append((new_lp - ref_lp).mean())

    if not policy_terms:
        zero = torch.zeros((), device=device)
        return _LossParts(zero, zero, zero, zero, 0)

    policy = torch.stack(policy_terms).mean()
    entropy_bonus = torch.stack(entropy_terms).mean()
    kl = torch.stack(kl_terms).mean() if kl_terms else torch.zeros((), device=device)

    total = policy - cfg.entropy_coeff * entropy_bonus + cfg.kl_coeff * kl
    return _LossParts(total, policy, entropy_bonus, kl, total_tokens)


def _lr_factor(step: int, warmup: int, max_steps: int) -> float:
    """Linear warmup, then cosine decay to 10% of peak over the remainder."""
    if step < warmup:
        return float(step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(max_steps - warmup, 1)
    cos = 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))
    return 0.1 + 0.9 * cos


def train(
    *,
    model: torch.nn.Module,
    tokenizer,
    train_examples: Sequence[ReasoningExample],
    cfg: TrainConfig,
    entropy_cfg: EntropyConfig,
    probe_examples: Sequence[ReasoningExample],
    output_dir: Path,
    ref_model: torch.nn.Module | None = None,
    eval_fn: EvalFn | None = None,
) -> None:
    """Run DAPO training. W&B must already be initialized by the caller.

    ``ref_model`` is only consulted when ``cfg.kl_coeff > 0``. ``eval_fn``, if
    provided, is called every ``cfg.save_every`` steps and its returned
    metrics are logged as ``eval/*``.
    """
    import wandb

    set_global_seeds(cfg.seed)
    device = next(model.parameters()).device
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)

    optimizer = _build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _lr_factor(s, cfg.warmup_steps, cfg.max_steps)
    )

    probe = sample_probe_set(probe_examples, entropy_cfg.probe_set_size, entropy_cfg.probe_seed)
    rng = random.Random(cfg.seed)

    filtered_total = 0
    groups_seen = 0

    step = 0
    while step < cfg.max_steps:
        t0 = time.time()
        prompt_idxs = rng.sample(range(len(train_examples)), k=cfg.batch_size)
        prompt_batch = [train_examples[i] for i in prompt_idxs]

        groups = generate_rollout_groups(
            model=model,
            tokenizer=tokenizer,
            prompts=prompt_batch,
            rollouts_per_prompt=cfg.rollouts_per_prompt,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_prompt_length=cfg.max_prompt_length,
        )

        # Dynamic-sampling filter (CLAUDE.md §3.1).
        groups_seen += len(groups)
        surviving: list[tuple[RolloutGroup, np.ndarray]] = []
        rewards_flat: list[float] = []
        for g in groups:
            r = _group_rewards(g, cfg.reward_type)
            rewards_flat.extend(r.tolist())
            if np.all(r == r[0]):
                filtered_total += 1
                continue
            surviving.append((g, _normalize_advantages(r)))

        filtered_ratio = (
            filtered_total / max(groups_seen, 1) if groups_seen else 0.0
        )

        if not surviving:
            wandb.log(
                {
                    "train/filtered_ratio": filtered_ratio,
                    "train/skipped_all_filtered": 1.0,
                    "train/reward_mean": float(np.mean(rewards_flat or [0.0])),
                    "train/reward_std": float(np.std(rewards_flat or [0.0])),
                },
                step=step,
            )
            step += 1
            continue

        # Gradient accumulation across surviving groups.
        optimizer.zero_grad(set_to_none=True)
        model.train()
        accum_parts: list[_LossParts] = []
        for i, (g, advs) in enumerate(surviving):
            parts = _compute_group_loss(model, g, advs, cfg, device, ref_model)
            if parts.n_tokens == 0:
                continue
            scaled = parts.total / cfg.gradient_accumulation_steps
            scaled.backward()
            accum_parts.append(parts)

        if accum_parts:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # Stack scalars for logging.
        rewards_np = np.array(rewards_flat, dtype=np.float32)
        log_payload = {
            "train/loss": float(
                torch.stack([p.total for p in accum_parts]).mean().detach().item()
                if accum_parts
                else 0.0
            ),
            "train/policy_loss": float(
                torch.stack([p.policy for p in accum_parts]).mean().detach().item()
                if accum_parts
                else 0.0
            ),
            "train/entropy_bonus": float(
                torch.stack([p.entropy_bonus for p in accum_parts]).mean().detach().item()
                if accum_parts
                else 0.0
            ),
            "train/kl_penalty": float(
                torch.stack([p.kl_penalty for p in accum_parts]).mean().detach().item()
                if accum_parts
                else 0.0
            ),
            "train/reward_mean": float(rewards_np.mean()) if rewards_np.size else 0.0,
            "train/reward_std": float(rewards_np.std()) if rewards_np.size else 0.0,
            "train/filtered_ratio": filtered_ratio,
            "train/lr": float(scheduler.get_last_lr()[0]),
            "train/step_time_s": time.time() - t0,
        }
        wandb.log(log_payload, step=step)
        log.info("step=%d %s", step, log_payload)

        # Entropy snapshot cadence.
        if step > 0 and step % cfg.entropy_capture_every == 0:
            df = capture_entropy_snapshot(
                model=model,
                tokenizer=tokenizer,
                probe_dataset=probe,
                step=step,
                config=entropy_cfg,
            )
            save_snapshot(df, step, str(output_dir))
            if entropy_cfg.log_to_wandb:
                log_snapshot_to_wandb(df, step)

        # Checkpoint + eval cadence.
        if step > 0 and step % cfg.save_every == 0:
            ckpt_dir = output_dir / "checkpoints" / f"step_{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            if eval_fn is not None:
                metrics = eval_fn(model, step)
                wandb.log(
                    {f"eval/{k}": v for k, v in metrics.items()}, step=step
                )

        step += 1
