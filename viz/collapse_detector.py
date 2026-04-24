"""Heuristic detection of entropy collapse events.

Definition (CLAUDE.md PRD §5.6, restated): a layer is flagged as collapsed at
step ``t`` if its mean entropy has dropped by more than ``threshold`` (default
40%) relative to the first snapshot, sustained over a ``window``-step window
ending at ``t``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CollapseEvent:
    """A single (layer, step) pair where the collapse criterion was first met."""

    layer_idx: int
    step: int
    baseline_entropy: float
    current_entropy: float
    drop_fraction: float


def detect_collapse_events(
    trajectory: pd.DataFrame,
    threshold: float = 0.40,
    window: int = 200,
) -> list[CollapseEvent]:
    """Return the first step at which each layer crosses the collapse threshold.

    ``trajectory`` is the long-form DataFrame produced by
    ``viz.trajectory.load_trajectory``: columns ``step, layer_idx,
    mean_entropy``. The check uses the entropy at step 0 as baseline and only
    fires once the drop has been sustained for ``window`` steps.
    """
    events: list[CollapseEvent] = []
    for layer_idx, grp in trajectory.groupby("layer_idx"):
        grp_sorted = grp.sort_values("step").reset_index(drop=True)
        if grp_sorted.empty:
            continue

        baseline_step = int(grp_sorted.loc[0, "step"])
        baseline = float(grp_sorted.loc[0, "mean_entropy"])
        if baseline <= 0:
            continue

        for _, row in grp_sorted.iterrows():
            step = int(row["step"])
            current = float(row["mean_entropy"])
            drop = (baseline - current) / baseline
            if drop < threshold:
                continue
            if step - baseline_step < window:
                continue
            events.append(
                CollapseEvent(
                    layer_idx=int(layer_idx),
                    step=step,
                    baseline_entropy=baseline,
                    current_entropy=current,
                    drop_fraction=drop,
                )
            )
            break  # first crossing per layer
    return events
