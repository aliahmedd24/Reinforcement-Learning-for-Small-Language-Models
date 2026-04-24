"""Per-layer entropy heatmaps and cross-step GIF animations.

Matplotlib runs headless (Agg backend) so this module works on servers and
CI without a display (CLAUDE.md §8).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

log = logging.getLogger(__name__)


def load_snapshot(path: Path) -> pd.DataFrame:
    """Read one Parquet snapshot."""
    return pd.read_parquet(path)


def snapshot_to_matrix(df: pd.DataFrame) -> np.ndarray:
    """Reduce a snapshot to a ``[layer, token_position]`` mean-entropy matrix.

    Heads are averaged here, not at capture time (CLAUDE.md §7.4).
    """
    pivot = (
        df.groupby(["layer_idx", "token_position"])["mean_entropy"]
        .mean()
        .reset_index()
        .pivot(index="layer_idx", columns="token_position", values="mean_entropy")
        .sort_index()
    )
    return pivot.to_numpy()


def render_heatmap(
    df: pd.DataFrame,
    output_path: Path,
    title: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    """Render a single heatmap PNG from a snapshot DataFrame."""
    matrix = snapshot_to_matrix(df)
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(
        matrix, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax
    )
    ax.set_xlabel("token position")
    ax.set_ylabel("layer index")
    if title:
        ax.set_title(title)
    fig.colorbar(im, ax=ax, label="mean entropy (nats)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_gif(
    snapshot_paths: Sequence[Path],
    output_path: Path,
    frame_duration_ms: int = 400,
) -> Path:
    """Stack rendered heatmaps from each snapshot into an animated GIF.

    The input list must already be sorted by training step; we don't sort here
    because callers sometimes pick a subset.
    """
    frame_dir = output_path.parent / f"{output_path.stem}_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)

    # Compute a shared color range across frames for a stable animation.
    matrices = [snapshot_to_matrix(load_snapshot(p)) for p in snapshot_paths]
    vmin = min(np.nanmin(m) for m in matrices)
    vmax = max(np.nanmax(m) for m in matrices)

    frame_files: list[Path] = []
    for path, matrix in zip(snapshot_paths, matrices):
        step = _step_from_filename(path)
        frame = frame_dir / f"frame_{step:06d}.png"
        df = load_snapshot(path)
        render_heatmap(
            df, frame, title=f"step {step}", vmin=float(vmin), vmax=float(vmax)
        )
        frame_files.append(frame)

    frames = [Image.open(f).convert("RGBA") for f in frame_files]
    if not frames:
        raise ValueError("no frames rendered; check snapshot_paths")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        format="GIF",
    )
    log.info("wrote heatmap GIF with %d frames: %s", len(frames), output_path)
    return output_path


def _step_from_filename(path: Path) -> int:
    """Parse the zero-padded step from a ``step_{N:06d}.parquet`` filename."""
    stem = path.stem
    if not stem.startswith("step_"):
        raise ValueError(f"unexpected snapshot filename: {path}")
    return int(stem.removeprefix("step_"))
