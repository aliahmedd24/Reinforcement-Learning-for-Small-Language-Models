"""GSM8K evaluation loop.

Uses the same custom rollout generator as training (CLAUDE.md §10) so the
distribution under test matches the distribution under training.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

import torch

from configs import load_train_config
from data.dataset import ReasoningExample, load_jsonl, format_chat_prompt
from eval.metrics import exact_match_accuracy
from training.rollout import sample_one

log = logging.getLogger(__name__)


@torch.no_grad()
def _greedy_generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
) -> str:
    """Greedy (temperature→0-ish) single-shot generation used for eval accuracy."""
    device = next(model.parameters()).device
    chat = format_chat_prompt(tokenizer, prompt)
    enc = tokenizer(chat, return_tensors="pt").to(device)
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id or eos

    resp_ids, _ = sample_one(
        model=model,
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=max_new_tokens,
        temperature=1e-4,  # effectively greedy via softmax argmax
        top_p=1.0,
        eos_token_id=eos,
        pad_token_id=pad,
    )
    return tokenizer.decode(resp_ids.tolist(), skip_special_tokens=True)


def evaluate(
    model,
    tokenizer,
    examples: Sequence[ReasoningExample],
    max_new_tokens: int,
) -> dict[str, float | list[str]]:
    """Run greedy eval over ``examples`` and return accuracy + raw generations."""
    gens: list[str] = []
    refs: list[str] = []
    for ex in examples:
        gens.append(_greedy_generate(model, tokenizer, ex.prompt, max_new_tokens))
        refs.append(ex.answer)
    acc = exact_match_accuracy(gens, refs)
    return {"accuracy": acc, "generations": gens, "references": refs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone GSM8K eval")
    parser.add_argument("--config", type=Path, default=Path("configs/train_config.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/cache/gsm8k/test.jsonl"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_train_config(args.config)

    from model.loader import load_model_with_hooks

    model, tokenizer, _ = load_model_with_hooks(
        model_id=str(args.checkpoint),
        quantize=cfg.quantize,
        attach_hooks=False,
        device=cfg.device,
    )
    model.eval()

    examples = load_jsonl(args.data)[: args.limit]
    result = evaluate(model, tokenizer, examples, cfg.max_new_tokens)
    log.info("accuracy=%.4f over n=%d", result["accuracy"], len(examples))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "accuracy": result["accuracy"],
                    "n": len(examples),
                    "generations": result["generations"],
                    "references": result["references"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
