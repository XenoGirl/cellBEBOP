"""Cell divisions from division-CNN predictions: filtering, classification and hourly rates.

This module implements the last part of the methods section "Cell division
quantification". The CNN (see :mod:`cellbebop.inference`) assigns every
segmented nucleus in every frame one of four classes. Metaphase and daughter
cell predictions with probability >= 0.9 are taken as candidate events
(:func:`cellbebop.inference.predicted_class_events`) and then filtered in three
steps:

1. :func:`pair_division_events` removes isolated false positives: a metaphase
   needs a daughter cell nearby shortly after it, and vice versa.
2. :func:`suppress_events` keeps one detection per division, because the same
   event is usually detected in several consecutive frames.
3. :func:`classify_divisions` calls a division symmetric if two daughter cells
   appear in the basal plane, and asymmetric if only one does.

:func:`hourly_division_rates` then divides the number of divisions per hour by
the mean number of nuclei per frame in that hour.

All event tables have the columns ``T`` (frame), ``Y``, ``X`` (pixels) and
``pred_conf`` (CNN probability of the predicted class).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def pair_division_events(
    metaphases: pd.DataFrame,
    daughters: pd.DataFrame,
    radius: float = 35,
    window: tuple[int, int] = (1, 5),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only metaphases followed by a daughter cell, and daughters preceded by a metaphase.

    A metaphase at frame t is kept if a daughter cell prediction lies within
    ``radius`` pixels in any of the frames t+1 ... t+4. A daughter cell at frame t
    is kept if a metaphase lies within ``radius`` pixels in frames t-1 ... t-4.

    Args:
        metaphases: Metaphase predictions (``T, X, Y``).
        daughters: Daughter cell predictions (``T, X, Y``).
        radius: Maximum distance in pixels (35 px in the paper).
        window: Frame offsets searched, as ``(first, last + 1)``; ``(1, 5)`` means 1-4 frames.

    Returns:
        The kept metaphases and the kept daughters (original rows and index).
    """
    div_groups = {t: group for t, group in metaphases.groupby("T")}
    dau_groups = {t: group for t, group in daughters.groupby("T")}

    def matching(groups, other, direction):
        retained = []
        for t, group in groups.items():
            candidates = [other[t + direction * dt][["X", "Y"]].to_numpy(dtype=float)
                          for dt in range(*window) if t + direction * dt in other]
            if not candidates:
                continue
            coords = group[["X", "Y"]].to_numpy(dtype=float)
            distance = np.linalg.norm(coords[:, None, :] - np.vstack(candidates)[None, :, :], axis=2)
            retained.extend(group.index[(distance <= radius).any(axis=1)])
        return retained

    return (
        metaphases.loc[sorted(matching(div_groups, dau_groups, 1))].copy(),
        daughters.loc[sorted(matching(dau_groups, div_groups, -1))].copy(),
    )


def suppress_events(events: pd.DataFrame, radius: float, frames: int, keep: str) -> pd.DataFrame:
    """Keep one detection per event (non-maximum suppression in space and time).

    Events are visited from the latest to the earliest (``keep="last"``, used for
    metaphases: the last frame before the cell separates) or from the earliest to
    the latest (``keep="first"``, used for daughter cells: the first frame after
    separation). Each kept event removes the not-yet-visited events within
    ``radius`` pixels and ``frames`` frames of it. Within the same frame,
    higher-confidence events are visited first; events in the same frame do not
    remove each other.

    Args:
        events: Paired metaphase or daughter cell events.
        radius: Suppression radius in pixels (paper: 20 px metaphase, 15 px daughter).
        frames: Suppression window in frames (paper: 5).
        keep: ``"last"`` or ``"first"``.

    Returns:
        The kept events, sorted by frame.
    """
    if keep not in {"first", "last"}:
        raise ValueError("keep must be 'first' or 'last'.")
    ordered = events.sort_values(["T", "pred_conf"], ascending=[keep == "first", False]).reset_index()
    if ordered.empty:
        return ordered
    coords = ordered[["X", "Y"]].to_numpy(dtype=float)
    times = ordered["T"].to_numpy()
    tree = cKDTree(coords)
    suppressed = np.zeros(len(ordered), dtype=bool)
    kept = []
    for i in range(len(ordered)):
        if suppressed[i]:
            continue
        kept.append(i)
        for j in tree.query_ball_point(coords[i], r=radius):
            if ((keep == "last" and times[j] < times[i]) or (keep == "first" and times[j] > times[i])):
                if abs(times[j] - times[i]) <= frames:
                    suppressed[j] = True
    return ordered.iloc[kept].sort_values("T").reset_index(drop=True)


def classify_divisions(
    metaphases: pd.DataFrame,
    paired_daughters: pd.DataFrame,
    radius: float = 40,
    window: tuple[int, int] = (1, 5),
) -> pd.DataFrame:
    """Classify each division as symmetric or asymmetric from its daughter cells.

    For each division (a kept metaphase at frame t), the daughter cell
    predictions within ``radius`` pixels are counted separately in each of the
    frames t+1 ... t+4, and the maximum of these counts is taken. Two or more
    daughters means both daughters are in the basal plane (**symmetric**); one
    means only one daughter enters the basal plane (**asymmetric**). The paired
    daughters are used before suppression, so both daughters can be counted.

    Args:
        metaphases: Divisions, i.e. metaphases after :func:`suppress_events`.
        paired_daughters: Daughter cells after :func:`pair_division_events` (before suppression).
        radius: Search radius in pixels (40 px in the paper).
        window: Frame offsets searched, as ``(first, last + 1)``.

    Returns:
        ``metaphases`` with ``n_daughters`` and ``division_class`` (``"Symmetric"`` / ``"Asymmetric"``).
    """
    groups = {t: group for t, group in paired_daughters.groupby("T")}
    counts = []
    for row in metaphases.itertuples(index=False):
        max_count = 0
        for dt in range(*window):
            daughters = groups.get(row.T + dt)
            if daughters is None:
                continue
            delta = daughters[["X", "Y"]].to_numpy(dtype=float) - np.array([row.X, row.Y])
            max_count = max(max_count, int((np.linalg.norm(delta, axis=1) <= radius).sum()))
        counts.append(max_count)
    result = metaphases.copy()
    result["n_daughters"] = counts
    result["division_class"] = np.where(result["n_daughters"] >= 2, "Symmetric", "Asymmetric")
    return result


def hourly_nonfragment_counts(
    cells: pd.DataFrame, threshold: float = 0.8, frames_per_hour: int = 60, max_frames: int | None = None
) -> pd.Series:
    """Mean number of non-fragment nuclei per frame in each hour.

    Every row of the prediction table is one segmented nucleus in one frame;
    rows with fragment probability < ``threshold`` are counted per frame and the
    frame counts are averaged per hour.

    Args:
        cells: Full division-CNN prediction table.
        threshold: Fragment probability from which a nucleus is excluded (0.8).
        frames_per_hour: Frames per hour.
        max_frames: Ignore frames from this frame on; ``None`` keeps all.

    Returns:
        ``mean_cells`` indexed by hour bin.
    """
    cells = cells if max_frames is None else cells[cells["T"] < max_frames]
    counts = cells.loc[cells["prob_cell_fragments"] < threshold].groupby("T").size()
    return counts.groupby((counts.index // frames_per_hour).astype(int)).mean().rename("mean_cells")


def hourly_division_rates(
    divisions: pd.DataFrame,
    cells: pd.DataFrame,
    threshold: float = 0.8,
    frames_per_hour: int = 60,
    max_frames: int | None = None,
) -> pd.DataFrame:
    """Divisions per hour, normalized by the number of nuclei.

    ``normalized_rate`` = number of divisions in the hour / mean number of
    non-fragment nuclei per frame in that hour, i.e. the fraction of nuclei
    dividing per hour. Calculated for all divisions and separately for
    symmetric and asymmetric divisions.

    Args:
        divisions: Output of :func:`classify_divisions`.
        cells: Full division-CNN prediction table (for the number of nuclei).
        threshold: Fragment probability from which a nucleus is not counted (0.8).
        frames_per_hour: Frames per hour.
        max_frames: Ignore frames from this frame on (analysis window); ``None`` keeps all.

    Returns:
        One row per ``hour_bin`` and ``division_class`` (``All``, ``Symmetric``,
        ``Asymmetric``) with ``event_count``, ``mean_cells`` and ``normalized_rate``.
    """
    if max_frames is not None:
        divisions = divisions[divisions["T"] < max_frames]
    means = hourly_nonfragment_counts(cells, threshold, frames_per_hour, max_frames)
    hours = sorted(set(means.index) | set((divisions["T"] // frames_per_hour).astype(int)))
    rows = []
    for hour in hours:
        subset = divisions[(divisions["T"] // frames_per_hour).astype(int) == hour]
        mean = means.get(hour, np.nan)
        for category in ("All", "Symmetric", "Asymmetric"):
            count = len(subset) if category == "All" else int((subset["division_class"] == category).sum())
            rows.append({"hour_bin": hour, "division_class": category, "event_count": count,
                         "mean_cells": mean, "normalized_rate": count / mean if mean > 0 else np.nan})
    return pd.DataFrame(rows, columns=["hour_bin", "division_class", "event_count", "mean_cells", "normalized_rate"])


def detect_divisions(predictions: pd.DataFrame, settings: dict, event_confidence: float = 0.9) -> dict[str, pd.DataFrame]:
    """Run the three filtering steps for one recording.

    Args:
        predictions: Full division-CNN prediction table.
        settings: The ``division_analysis`` section of the config.
        event_confidence: Minimum probability of a metaphase or daughter prediction (0.9).

    Returns:
        Tables keyed by ``metaphases`` and ``daughters`` (candidates), ``paired_metaphases``,
        ``paired_daughters``, ``suppressed_daughters`` and ``divisions`` (classified).
    """
    from .inference import predicted_class_events

    metaphases = predicted_class_events(predictions, "metaphase", event_confidence)
    daughters = predicted_class_events(predictions, "daughter_cell", event_confidence)
    paired_m, paired_d = pair_division_events(
        metaphases, daughters, settings["pair_radius_px"], tuple(settings["pair_window"])
    )
    kept_m = suppress_events(paired_m, settings["metaphase_nms_radius_px"], settings["nms_frames"], "last")
    kept_d = suppress_events(paired_d, settings["daughter_nms_radius_px"], settings["nms_frames"], "first")
    divisions = classify_divisions(
        kept_m, paired_d, settings["daughter_count_radius_px"], tuple(settings["daughter_count_window"])
    )
    return {
        "metaphases": metaphases,
        "daughters": daughters,
        "paired_metaphases": paired_m,
        "paired_daughters": paired_d,
        "suppressed_daughters": kept_d,
        "divisions": divisions,
    }
