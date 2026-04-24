"""PyTorch Dataset wrappers for DAPO rollouts.

The rollout loop needs raw prompts (the tokenizer is applied per-rollout with
chat templating); evaluation needs tokenized prompts with their reference
answers. Both forms live here.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from torch.utils.data import Dataset

log = logging.getLogger(__name__)

_COT_INSTRUCTION = (
    "Solve the following problem step by step. Put your final numeric answer "
    "on its own line after the marker #### ."
)


@dataclass(frozen=True)
class ReasoningExample:
    """A single reasoning problem with a reference final answer."""

    prompt: str
    answer: str
    solution: str | None = None


def load_jsonl(path: Path) -> list[ReasoningExample]:
    """Read a JSONL file of {prompt, answer, solution} records."""
    out: list[ReasoningExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out.append(
                ReasoningExample(
                    prompt=row["prompt"],
                    answer=row["answer"],
                    solution=row.get("solution"),
                )
            )
    return out


def format_chat_prompt(tokenizer, problem: str) -> str:
    """Wrap a raw problem in Qwen's chat template and prepend CoT instruction."""
    messages = [
        {"role": "system", "content": _COT_INSTRUCTION},
        {"role": "user", "content": problem},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


class ReasoningDataset(Dataset):
    """Dataset of raw reasoning examples. Tokenization is caller-side."""

    def __init__(self, examples: Sequence[ReasoningExample]) -> None:
        self._examples = list(examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int) -> ReasoningExample:
        return self._examples[idx]


def sample_probe_set(
    examples: Sequence[ReasoningExample],
    n: int,
    seed: int,
) -> list[ReasoningExample]:
    """Deterministically sample a fixed held-out probe set for entropy capture."""
    if n >= len(examples):
        return list(examples)
    rng = random.Random(seed)
    idxs = rng.sample(range(len(examples)), n)
    return [examples[i] for i in idxs]
