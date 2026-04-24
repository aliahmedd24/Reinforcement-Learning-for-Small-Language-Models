"""Persist entropy snapshots to Parquet and W&B.

The on-disk schema is load-bearing — downstream visualization reads the same
columns — so do not rename or drop columns without updating
``viz/heatmap.py``, ``viz/trajectory.py``, and
``viz/collapse_detector.py`` together (CLAUDE.md §10).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def save_snapshot(df: pd.DataFrame, step: int, output_dir: str) -> str:
    """Write a snapshot DataFrame as Parquet and return the path as a string.

    Filename format: ``entropy_snapshots/step_{step:06d}.parquet`` relative to
    ``output_dir``.
    """
    out = Path(output_dir) / "entropy_snapshots" / f"step_{step:06d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    log.info("wrote entropy snapshot step=%d rows=%d path=%s", step, len(df), out)
    return str(out)


def log_snapshot_to_wandb(df: pd.DataFrame, step: int) -> None:
    """Log layer-aggregated summary stats to W&B for a single snapshot.

    The full DataFrame is too large to log — it ships as a W&B Artifact
    elsewhere. Here we log one scalar per layer plus a global mean, so the
    run's dashboard shows entropy-by-layer drift over training.
    """
    import wandb

    if wandb.run is None:
        log.warning("wandb not initialized; skipping entropy log at step=%d", step)
        return

    by_layer = (
        df.groupby("layer_idx")["mean_entropy"]
        .mean()
        .reset_index()
        .sort_values("layer_idx")
    )

    payload: dict[str, float] = {
        "entropy/global_mean": float(df["mean_entropy"].mean()),
    }
    for _, row in by_layer.iterrows():
        payload[f"entropy/mean_by_layer/L{int(row['layer_idx']):02d}"] = float(
            row["mean_entropy"]
        )
    wandb.log(payload, step=step)
