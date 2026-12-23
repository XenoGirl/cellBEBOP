"""Track-based appearances and disappearances, step 2: candidate events.

A nucleus in a frame is a **candidate appearance** if its area ratio > 1.4 and
its intensity ratio > 1.3, and a **candidate disappearance** if both ratios are
< 0.75 (ratios to the values 5 frames earlier, see :mod:`cellbebop.quantification`).

Growth and shrinkage also happen around cell division, so nuclei predicted by
the division CNN as metaphase or daughter cell (probability >= 0.9) are never
candidates. Cell fragments (probability >= 0.8) are excluded as well, and are
also not counted as cells (``is_valid_cell``) when rates are normalized.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .quantification import AREA_RATIO_COL, INTENSITY_RATIO_COL, LABEL_COL


def label_keys(
    points: pd.DataFrame | None,
    segmentation: np.ndarray,
    stride: int,
    t_col: str,
    y_col: str,
    x_col: str,
) -> np.ndarray:
    """Find the nucleus label under each point (e.g. a CNN prediction), encoded as a number.

    Each (frame, label) pair is stored as one integer ``frame * stride + label``
    so that pairs can be compared quickly with ``np.isin``.

    Args:
        points: Detections with frame/y/x pixel columns.
        segmentation: TYX label stack.
        stride: Multiplier larger than the maximum label ID.
        t_col: Frame column name.
        y_col: Y column name.
        x_col: X column name.

    Returns:
        Sorted unique keys `frame * stride + label` for non-background hits.
    """
    if points is None or points.empty:
        return np.empty(0, dtype=np.int64)

    points = points.dropna(subset=[t_col, y_col, x_col])
    frame_count, height, width = segmentation.shape
    t = np.rint(points[t_col].to_numpy(dtype=float)).astype(np.int64)
    in_range = (t >= 0) & (t < frame_count)
    t = t[in_range]
    y = np.clip(np.rint(points[y_col].to_numpy(dtype=float)[in_range]).astype(np.int64), 0, height - 1)
    x = np.clip(np.rint(points[x_col].to_numpy(dtype=float)[in_range]).astype(np.int64), 0, width - 1)

    labels = segmentation[t, y, x].astype(np.int64)
    hit = labels > 0
    return np.unique(t[hit] * stride + labels[hit])


class EventGate:
    """Marks candidate appearances and disappearances, excluding divisions, daughter cells and fragments."""

    def __init__(
        self,
        columns: Mapping[str, str],
        inference_columns: Mapping[str, str],
        thresholds: Mapping[str, float],
    ):
        """Store column names and gating thresholds.

        Args:
            columns: Tracking column names from the config.
            inference_columns: Classifier-output column names from the config.
            thresholds: The `gating` section of the config.
        """
        self.frame_col = columns["frame"]
        self.inf = dict(inference_columns)
        self.t = dict(thresholds)

    def gate(
        self,
        quant_df: pd.DataFrame,
        segmentation: np.ndarray,
        inference_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add event flags to the quantification table.

        Adds `is_appearance`, `is_disappearance`, `gated_event_code` (1 appearance,
        2 disappearance) and `is_valid_cell` (not a predicted fragment).

        Args:
            quant_df: Output of `TrackQuantifier.quantify`.
            segmentation: TYX label stack.
            inference_df: Classifier probabilities per detection.

        Returns:
            Copy of `quant_df` with the added columns.
        """
        inf, t = self.inf, self.t
        divisions = inference_df[inference_df[inf["metaphase"]] >= t["division_probability"]]
        daughters = inference_df[inference_df[inf["daughter"]] >= t["daughter_probability"]]
        fragments = inference_df[inference_df[inf["fragment"]] >= t["fragment_probability"]]

        stride = int(segmentation.max()) + 1
        coords = (inf["t"], inf["y"], inf["x"])
        frames = quant_df[self.frame_col].to_numpy(dtype=np.int64)
        keys = frames * stride + quant_df[LABEL_COL].to_numpy(dtype=np.int64)
        is_division = np.isin(keys, label_keys(divisions, segmentation, stride, *coords))
        is_daughter = np.isin(keys, label_keys(daughters, segmentation, stride, *coords))
        is_fragment = np.isin(keys, label_keys(fragments, segmentation, stride, *coords))
        excluded = is_division | is_daughter | is_fragment

        area, intensity = quant_df[AREA_RATIO_COL], quant_df[INTENSITY_RATIO_COL]
        appearance = (area > t["area_appearance"]) & (intensity > t["intensity_appearance"])
        disappearance = (area < t["area_disappearance"]) & (intensity < t["intensity_disappearance"])

        gated = quant_df.copy()
        gated["is_appearance"] = appearance.to_numpy() & ~excluded
        gated["is_disappearance"] = disappearance.to_numpy() & ~excluded
        gated["gated_event_code"] = 0
        gated.loc[gated["is_appearance"], "gated_event_code"] = 1
        gated.loc[gated["is_disappearance"], "gated_event_code"] = 2
        gated["gated_event_code"] = gated["gated_event_code"].astype(np.uint8)
        gated["is_valid_cell"] = ~is_fragment
        return gated
