"""Single-entry-point training orchestrator.

Order matters (CLAUDE.md §6 + §8):

1. Initialize W&B *before* loading the model so the run is open when the
   first metrics are emitted.
2. Load the model with hooks attached so the entropy snapshot path works
   from step 0 onward.
3. Run a smoke entropy capture before launching the full loop (CLAUDE.md
   §7.5) — this catches missing hooks early instead of N hours in.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import torch
import wandb

from configs import load_entropy_config, load_train_config
from data.dataset import format_chat_prompt, load_jsonl, sample_probe_set
from data.download import download_gsm8k
from entropy.aggregator import capture_entropy_snapshot
from eval.benchmark import evaluate
from eval.metrics import kl_from_base
from model.loader import load_model_with_hooks
from training.dapo_trainer import set_global_seeds, train

log = logging.getLogger(__name__)


def _ensure_dataset(data_dir: Path) -> dict[str, Path]:
    paths = {
        "train": data_dir / "gsm8k" / "train.jsonl",
        "test": data_dir / "gsm8k" / "test.jsonl",
    }
    if not all(p.exists() for p in paths.values()):
        log.info("dataset not cached, downloading to %s", data_dir)
        return download_gsm8k(data_dir)
    return paths


def _resolve_run_dir(output_dir: str, run_name: str | None) -> Path:
    name = run_name or time.strftime("run_%Y%m%d_%H%M%S")
    out = Path(output_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="DAPO training entry point")
    parser.add_argument(
        "--train-config", type=Path, default=Path("configs/train_config.yaml")
    )
    parser.add_argument(
        "--entropy-config", type=Path, default=Path("configs/entropy_config.yaml")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/cache"))
    parser.add_argument(
        "--smoke", action="store_true", help="run only the entropy smoke test and exit"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Quiet noisy third-party loggers — keep our own at INFO.
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # 8GB-friendly CUDA tweaks: expandable_segments avoids fragmentation OOMs
    # on Linux, but isn't supported on Windows — only set it when it'll help.
    # TF32 + bf16 matmul is a free speedup on Ada/Blackwell-class cards.
    if os.name != "nt":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = load_train_config(args.train_config)
    ent_cfg = load_entropy_config(args.entropy_config)
    set_global_seeds(cfg.seed)

    run_dir = _resolve_run_dir(cfg.output_dir, cfg.run_name)
    log.info("run dir: %s", run_dir)

    wandb.init(
        entity="aliahmedibrahim24906-constructor-university",
        project="Reinforcement Learning for SLM (qwen2.5-1B)",
        name=run_dir.name,
        config={**cfg.model_dump(), **{f"entropy/{k}": v for k, v in ent_cfg.model_dump().items()}},
        tags=["dapo", "qwen2.5-1.5b", "entropy-cartography"],
        dir=str(run_dir),
    )
    Path("runs").mkdir(parents=True, exist_ok=True)
    with Path("runs/run_log.txt").open("a", encoding="utf-8") as fh:
        fh.write(f"{run_dir}\t{wandb.run.url}\n")

    paths = _ensure_dataset(args.data_dir)
    train_examples = load_jsonl(paths["train"])
    test_examples = load_jsonl(paths["test"])
    log.info("loaded %d train and %d test examples", len(train_examples), len(test_examples))

    lora_kwargs = (
        {
            "r": cfg.lora_r,
            "alpha": cfg.lora_alpha,
            "dropout": cfg.lora_dropout,
            "target_modules": cfg.lora_target_modules,
        }
        if cfg.use_lora
        else None
    )
    model, tokenizer, hook_registry = load_model_with_hooks(
        model_id=cfg.model_id,
        quantize=cfg.quantize,
        attach_hooks=True,
        device=cfg.device,
        gradient_checkpointing=cfg.gradient_checkpointing,
        lora=lora_kwargs,
    )

    # Smoke test (CLAUDE.md §7.5): catch missing-hook bugs before the real run.
    smoke_probe = sample_probe_set(test_examples, n=2, seed=ent_cfg.probe_seed)
    smoke_df = capture_entropy_snapshot(
        model=model, tokenizer=tokenizer, probe_dataset=smoke_probe, step=0, config=ent_cfg
    )
    assert not smoke_df["mean_entropy"].isna().all(), "smoke entropy is all-NaN — hooks broken"
    assert smoke_df["mean_entropy"].dropna().between(0, 12).all(), "entropy out of expected range"
    log.info(
        "entropy smoke OK: %d rows, mean=%.3f",
        len(smoke_df),
        float(smoke_df["mean_entropy"].mean()),
    )
    if args.smoke:
        log.info("smoke-only mode; exiting")
        return

    probe_examples = sample_probe_set(test_examples, ent_cfg.probe_set_size, ent_cfg.probe_seed)

    eval_subset = test_examples[: cfg.eval_subset_size]

    log.info("loading frozen reference copy of %s for KL", cfg.model_id)
    ref_model, _, _ = load_model_with_hooks(
        model_id=cfg.model_id,
        quantize=cfg.quantize,
        attach_hooks=False,
        device=cfg.device,
        gradient_checkpointing=False,
        lora=None,
    )
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()

    # Tokenize a small fixed KL probe (held out from training) once up front.
    kl_probe = sample_probe_set(test_examples, n=min(16, len(test_examples)), seed=cfg.seed + 1)
    kl_texts = [format_chat_prompt(tokenizer, ex.prompt) for ex in kl_probe]
    kl_batch = tokenizer(
        kl_texts, return_tensors="pt", padding=True, truncation=True, max_length=512
    )

    def eval_callback(trained_model: torch.nn.Module, step: int) -> dict[str, float]:
        result = evaluate(trained_model, tokenizer, eval_subset, cfg.max_new_tokens)
        kl = kl_from_base(
            trained_model,
            ref_model,
            kl_batch["input_ids"],
            kl_batch["attention_mask"],
        )
        return {"accuracy": float(result["accuracy"]), "kl_from_base": kl}

    train(
        model=model,
        tokenizer=tokenizer,
        train_examples=train_examples,
        cfg=cfg,
        entropy_cfg=ent_cfg,
        probe_examples=probe_examples,
        output_dir=run_dir,
        ref_model=ref_model if cfg.kl_coeff > 0.0 else None,
        eval_fn=eval_callback,
    )

    log.info("training complete, finalizing W&B run")
    wandb.finish()


if __name__ == "__main__":
    main()
