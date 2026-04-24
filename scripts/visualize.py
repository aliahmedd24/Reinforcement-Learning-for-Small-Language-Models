"""Generate all entropy visualizations from a run's saved Parquet snapshots."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from viz.collapse_detector import detect_collapse_events
from viz.heatmap import build_gif, render_heatmap, load_snapshot
from viz.trajectory import load_trajectory, plot_trajectories

log = logging.getLogger(__name__)


def _list_snapshots(run_dir: Path) -> list[Path]:
    paths = sorted((run_dir / "entropy_snapshots").glob("step_*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"no entropy snapshots under {run_dir / 'entropy_snapshots'}"
        )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Render entropy cartography artifacts")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--frame-duration-ms", type=int, default=400)
    parser.add_argument("--collapse-threshold", type=float, default=0.40)
    parser.add_argument("--collapse-window", type=int, default=200)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    out_dir = args.run_dir / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    snaps = _list_snapshots(args.run_dir)
    log.info("found %d snapshots", len(snaps))

    # Per-snapshot heatmaps + GIF.
    for path in snaps:
        df = load_snapshot(path)
        step = int(path.stem.removeprefix("step_"))
        render_heatmap(df, out_dir / f"heatmap_step_{step:06d}.png", title=f"step {step}")
    build_gif(snaps, out_dir / "heatmap.gif", frame_duration_ms=args.frame_duration_ms)

    # Trajectory + collapse annotations.
    traj = load_trajectory(snaps)
    events = detect_collapse_events(
        traj, threshold=args.collapse_threshold, window=args.collapse_window
    )
    for ev in events:
        log.info(
            "collapse: layer=%d step=%d drop=%.1f%%",
            ev.layer_idx,
            ev.step,
            100 * ev.drop_fraction,
        )
    plot_trajectories(
        traj,
        out_dir / "trajectory_grouped.png",
        group_by_thirds=True,
        collapse_events=[(e.layer_idx, e.step) for e in events],
    )
    plot_trajectories(
        traj,
        out_dir / "trajectory_per_layer.png",
        group_by_thirds=False,
        collapse_events=[(e.layer_idx, e.step) for e in events],
    )
    log.info("wrote viz artifacts to %s", out_dir)


if __name__ == "__main__":
    main()
