#!/usr/bin/env bash
# Single entry point for a full DAPO training run (CLAUDE.md §12).
# Picks up configs from configs/*.yaml; override via env or arg pass-through.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${PYTHONPATH:-$REPO_ROOT}"

python -m scripts.train \
  --train-config "${TRAIN_CONFIG:-configs/train_config.yaml}" \
  --entropy-config "${ENTROPY_CONFIG:-configs/entropy_config.yaml}" \
  "$@"
