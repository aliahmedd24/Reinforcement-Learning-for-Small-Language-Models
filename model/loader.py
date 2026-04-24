"""Load Qwen2.5-1.5B with optional 4-bit quantization + attention hooks.

Forward hooks require eager attention (SDPA / FlashAttention fuse the softmax
and never materialize the weight matrix the hook needs). When
``attach_hooks=True`` we force ``attn_implementation="eager"``.
"""

from __future__ import annotations

import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer
from torch.utils.hooks import RemovableHandle

from model.hooks import register_entropy_hooks

log = logging.getLogger(__name__)


def _build_quantization_config():
    """Return a bnb 4-bit config. Imports lazily so CPU-only dev still works."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_model_with_hooks(
    model_id: str,
    quantize: bool = True,
    attach_hooks: bool = True,
    device: str = "cuda",
    gradient_checkpointing: bool = False,
    lora: dict | None = None,
) -> tuple[AutoModelForCausalLM, PreTrainedTokenizer, dict[int, RemovableHandle]]:
    """Load model, tokenizer, and (optionally) entropy hooks.

    Returns ``(model, tokenizer, hook_registry)``. ``hook_registry`` maps a
    zero-based layer index to its ``RemovableHandle``; it is empty when
    ``attach_hooks`` is false.
    """
    log.info(
        "loading %s (quantize=%s, attach_hooks=%s, device=%s)",
        model_id,
        quantize,
        attach_hooks,
        device,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager" if attach_hooks else "sdpa",
    }
    if quantize:
        kwargs["quantization_config"] = _build_quantization_config()
    else:
        kwargs["device_map"] = device

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.config.output_attentions = False

    if quantize:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    if lora is not None:
        from peft import LoraConfig, get_peft_model

        peft_cfg = LoraConfig(
            r=int(lora["r"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=list(lora["target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
        log.info("LoRA enabled: r=%d alpha=%d", peft_cfg.r, peft_cfg.lora_alpha)

    registry: dict[int, RemovableHandle] = {}
    if attach_hooks:
        # PEFT wraps the base model; reach through to find the decoder.
        base = getattr(model, "base_model", model)
        base = getattr(base, "model", base)
        registry = register_entropy_hooks(base)
        n_layers = len(base.model.layers) if hasattr(base, "model") else len(base.layers)
        assert len(registry) == n_layers, (
            f"hook registry length {len(registry)} != num layers {n_layers}"
        )

    return model, tokenizer, registry
