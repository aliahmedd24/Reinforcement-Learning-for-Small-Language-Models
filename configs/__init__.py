"""Typed config loaders. Configs are the source of truth (see CLAUDE.md §5)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class TrainConfig(BaseModel):
    """DAPO training hyperparameters. Mirrors configs/train_config.yaml."""

    model_id: str
    dataset: Literal["gsm8k", "math", "openhermes"]

    learning_rate: float
    batch_size: int = Field(gt=0)
    rollouts_per_prompt: int = Field(gt=1, description="DAPO requires G > 1")
    gradient_accumulation_steps: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    warmup_steps: int = Field(ge=0)

    clip_low: float = Field(gt=0.0, lt=1.0)
    clip_high: float = Field(gt=0.0, lt=1.0)
    entropy_coeff: float = Field(ge=0.0)
    kl_coeff: float = Field(ge=0.0)

    max_new_tokens: int = Field(gt=0)
    temperature: float = Field(gt=0.0)
    top_p: float = Field(gt=0.0, le=1.0)

    reward_type: Literal["exact_match", "format", "combined"]

    save_every: int = Field(gt=0)
    eval_subset_size: int = Field(gt=0)

    entropy_capture_every: int = Field(gt=0)

    seed: int
    output_dir: str
    run_name: str | None = None

    quantize: bool
    device: str

    gradient_checkpointing: bool = False
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    optim: Literal["adamw", "paged_adamw_8bit"] = "adamw"
    max_prompt_length: int = Field(default=512, gt=0)

    @model_validator(mode="after")
    def _enforce_asymmetric_clip(self) -> "TrainConfig":
        if self.clip_low == self.clip_high:
            raise ValueError(
                "DAPO requires asymmetric clipping: clip_low != clip_high "
                "(see CLAUDE.md §3.1)"
            )
        return self


class EntropyConfig(BaseModel):
    """Entropy instrumentation settings. Mirrors configs/entropy_config.yaml."""

    probe_set_size: int = Field(gt=0)
    probe_split: str
    probe_seed: int

    prompt_only: bool
    mask_padding: bool
    epsilon: float = Field(gt=0.0)

    aggregate_heads: bool
    max_token_positions: int = Field(gt=0)
    probe_batch_size: int = Field(default=4, gt=0)

    snapshot_subdir: str
    parquet_compression: str
    log_to_wandb: bool


def load_train_config(path: str | Path) -> TrainConfig:
    """Load and validate DAPO training config from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return TrainConfig(**raw)


def load_entropy_config(path: str | Path) -> EntropyConfig:
    """Load and validate entropy instrumentation config from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return EntropyConfig(**raw)
