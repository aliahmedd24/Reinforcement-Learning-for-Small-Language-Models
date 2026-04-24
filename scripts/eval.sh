#!/usr/bin/env bash
# Standalone GSM8K eval against a checkpoint directory.
#   bash scripts/eval.sh path/to/checkpoint [--limit 200]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${PYTHONPATH:-$REPO_ROOT}"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <checkpoint_dir> [extra args]" >&2
  exit 1
fi

CHECKPOINT="$1"
shift

python -m eval.benchmark \
  --config "${TRAIN_CONFIG:-configs/train_config.yaml}" \
  --checkpoint "$CHECKPOINT" \
  --data "${EVAL_DATA:-data/cache/gsm8k/test.jsonl}" \
  "$@"
