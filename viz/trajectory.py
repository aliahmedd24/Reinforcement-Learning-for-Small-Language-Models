"""Per-layer entropy trajectories across training steps."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger(__name__)


def load_trajectory(snapshot_paths: Sequence[Path]) -> pd.DataFrame:
    """Concatenate snapshots into a long-form ``(step, layer_idx, mean_entropy)`` frame."""
    frames: list[pd.DataFrame] = []
    for path in snapshot_paths:
        df = pd.read_parquet(path)
        frames.append(
            df.groupby(["step", "layer_idx"])["mean_entropy"]
            .mean()
            .reset_index()
        )
    return pd.concat(frames, ignore_index=True).sort_values(["layer_idx", "step"])


def _layer_group(layer_idx: int, n_layers: int) -> str:
    if layer_idx < n_layers / 3:
        return "early"
    if layer_idx < 2 * n_layers / 3:
        return "mid"
    return "late"


def plot_trajectories(
    trajectory: pd.DataFrame,
    output_path: Path,
    group_by_thirds: bool = True,
    collapse_events: list[tuple[int, int]] | None = None,
) -> Path:
    """Render entropy-over-step lines (one per layer or per group)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    n_layers = int(trajectory["layer_idx"].max()) + 1

    if group_by_thirds:
        trajectory = trajectory.copy()
        trajectory["group"] = trajectory["layer_idx"].apply(
            lambda i: _layer_group(int(i), n_layers)
        )
        for grp_name, grp in trajectory.groupby("group"):
            agg = grp.groupby("step")["mean_entropy"].mean()
            ax.plot(agg.index, agg.values, label=f"{grp_name} layers", linewidth=2.0)
    else:
        for layer_idx, grp in trajectory.groupby("layer_idx"):
            ax.plot(
                grp["step"],
                grp["mean_entropy"],
                label=f"L{int(layer_idx)}",
                linewidth=1.0,
                alpha=0.8,
            )

    if collapse_events:
        for layer_idx, step in collapse_events:
            ax.axvline(step, linestyle="--", color="red", alpha=0.4, linewidth=1.0)
            ax.annotate(
                f"L{layer_idx}",
                xy=(step, ax.get_ylim()[1]),
                xytext=(0, -10),
                textcoords="offset points",
                fontsize=8,
                color="red",
            )

    ax.set_xlabel("training step")
    ax.set_ylabel("mean entropy (nats)")
    ax.set_title("Per-layer attention entropy over training")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path
