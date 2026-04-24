#!/usr/bin/env bash
# Render heatmaps + trajectory + collapse-annotated plots from saved snapshots.
#   bash scripts/visualize.sh path/to/run_dir
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="${PYTHONPATH:-$REPO_ROOT}"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <run_dir> [extra args]" >&2
  exit 1
fi

python -m scripts.visualize "$@"
