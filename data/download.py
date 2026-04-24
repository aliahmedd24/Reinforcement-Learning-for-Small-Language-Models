"""Download and preprocess reasoning datasets for DAPO training.

GSM8K is the primary dataset. Answers have the form "... #### <number>"; we
split that into a problem prompt and the final numeric answer string so the
reward function can compute exact match without dragging along the full
chain-of-thought.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

from datasets import load_dataset

log = logging.getLogger(__name__)

GSM8K_ANSWER_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")


def _extract_gsm8k_answer(answer_field: str) -> str:
    """Return the final numeric answer from a GSM8K 'answer' field."""
    match = GSM8K_ANSWER_RE.search(answer_field)
    if match is None:
        raise ValueError(f"no GSM8K answer delimiter in: {answer_field!r}")
    return match.group(1).replace(",", "").strip()


def _prepare_gsm8k(split: str, out_path: Path) -> int:
    """Materialize a JSONL file with {prompt, answer, solution} records."""
    ds = load_dataset("openai/gsm8k", "main", split=split)
    count = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in ds:
            answer = _extract_gsm8k_answer(row["answer"])
            record = {
                "prompt": row["question"].strip(),
                "answer": answer,
                "solution": row["answer"].strip(),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def download_gsm8k(output_dir: Path) -> dict[str, Path]:
    """Download GSM8K train + test splits to JSONL under output_dir."""
    paths = {
        "train": output_dir / "gsm8k" / "train.jsonl",
        "test": output_dir / "gsm8k" / "test.jsonl",
    }
    for split, path in paths.items():
        n = _prepare_gsm8k(split, path)
        log.info("wrote %d examples to %s", n, path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Download reasoning datasets")
    parser.add_argument("--output-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--dataset", default="gsm8k", choices=["gsm8k"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.dataset == "gsm8k":
        download_gsm8k(args.output_dir)


if __name__ == "__main__":
    main()
