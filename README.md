# entropy-map

DAPO fine-tuning of Qwen2.5-1.5B with per-token attention entropy instrumentation
across all transformer layers. Produces both a fine-tuned SLM and an "entropy
cartography" — a structured map of how token-level uncertainty evolves across
layers and training steps.

See `PRD.md` for the full specification and `CLAUDE.md` for engineering
contracts and invariants.

## Quickstart

```bash
pip install -r requirements.txt
wandb login

# Download + preprocess GSM8K
python -m data.download

# Full training run
bash scripts/train.sh

# Standalone eval against a checkpoint
bash scripts/eval.sh runs/latest

# Generate entropy visualizations from saved Parquet snapshots
bash scripts/visualize.sh runs/latest
```

## Layout

```
configs/    training + entropy-capture hyperparameters
data/       dataset download + PyTorch Dataset
model/      model loading + attention forward hooks
entropy/    per-token entropy capture, aggregation, export
training/   DAPO loss, rollout generation, reward functions
eval/       GSM8K benchmark + metrics (accuracy, KL, entropy)
viz/        heatmaps, trajectory plots, collapse detection
scripts/    single-entry-point shell scripts
```

## Key design choices

- DAPO loss uses asymmetric clipping (`clip_low != clip_high`), an explicit
  entropy bonus on the policy output distribution, and a dynamic-sampling filter
  that drops any prompt group whose rollouts all share the same reward.
- Attention entropy is computed from post-softmax attention weights via a
  module-level buffer populated by forward hooks. Raw attention tensors are
  never retained past the forward pass.
- Advantages are token-level and normalized within each prompt group, not across
  the batch.
- All hyperparameters live in `configs/*.yaml`; nothing is hardcoded in code.
