"""Forward hooks that capture raw post-softmax attention tensors.

The hook registry attaches one forward hook per ``Qwen2Attention`` module.
Captured tensors live in a module-level buffer (CLAUDE.md §4) — not on the
model itself — so the buffer is shared with downstream consumers without
reaching into ``model`` attributes.

Hooks are cheap but not free. During a pure training step we keep them
registered but toggle capture off with ``disable_capture()``; during an entropy
snapshot we wrap the forward in ``capture_context(model)`` which enables both
the module flag and ``output_attentions`` on the model config.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

import torch
from torch.utils.hooks import RemovableHandle

log = logging.getLogger(__name__)

_captured: dict[int, torch.Tensor] = {}
_capture_enabled: bool = False


def _iter_attention_modules(model) -> Iterator[torch.nn.Module]:
    """Yield each decoder layer's self-attention module, in order."""
    for layer in model.model.layers:
        yield layer.self_attn


def _make_hook(layer_idx: int):
    def _hook(module, args, output):
        if not _capture_enabled:
            return
        if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
            _captured[layer_idx] = output[1].detach()
    return _hook


def register_entropy_hooks(model) -> dict[int, RemovableHandle]:
    """Attach forward hooks on every attention layer of ``model``."""
    registry: dict[int, RemovableHandle] = {}
    for layer_idx, attn in enumerate(_iter_attention_modules(model)):
        handle = attn.register_forward_hook(_make_hook(layer_idx))
        registry[layer_idx] = handle
    log.info("registered entropy hooks on %d attention modules", len(registry))
    return registry


def remove_entropy_hooks(hook_registry: dict[int, RemovableHandle]) -> None:
    """Remove every hook handle in ``hook_registry`` and empty the dict."""
    for handle in hook_registry.values():
        handle.remove()
    hook_registry.clear()


def get_captured_attentions() -> dict[int, torch.Tensor]:
    """Return a shallow copy of the module-level capture buffer."""
    return dict(_captured)


def clear_captured_attentions() -> None:
    """Empty the module-level capture buffer."""
    _captured.clear()


def enable_capture() -> None:
    """Turn on capture for subsequent forward passes."""
    global _capture_enabled
    _capture_enabled = True


def disable_capture() -> None:
    """Turn off capture for subsequent forward passes."""
    global _capture_enabled
    _capture_enabled = False


@contextmanager
def capture_context(model):
    """Context manager that enables capture + ``output_attentions`` for a forward.

    Always clears the buffer on entry. On exit, restores the prior
    ``output_attentions`` setting and disables capture — even on error — so the
    training path that follows runs without attention-weight overhead.
    """
    prev = bool(getattr(model.config, "output_attentions", False))
    model.config.output_attentions = True
    clear_captured_attentions()
    enable_capture()
    try:
        yield
    finally:
        disable_capture()
        model.config.output_attentions = prev
