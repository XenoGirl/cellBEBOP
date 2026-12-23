"""Validation of detected appearances/disappearances against manual annotations.

Appearances and disappearances were annotated by hand as napari points in two
datasets (one control, one Has1 MO). An annotated event counts as **detected**
(true positive) if a successful event of the same type is found in the same
track within 10 frames. Each annotation is linked to a track through the nucleus
label under the point. Detected and annotated events are paired one-to-one
(minimizing the total time difference), and the false negative rate is the fraction of
annotations without a match.

The annotations are not exhaustive, so detected events without an annotation
are not counted as false positives; false positives are estimated by manual
review instead (:mod:`cellbebop.review`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .quantification import LABEL_COL

EVENT_TYPES = {
    "appearance": "successful appearance",
    "disappearance": "successful disappearance",
}


@dataclass
class GroundTruthResult:
    """Outputs of a ground-truth evaluation."""

    per_dataset: pd.DataFrame
    per_condition: pd.DataFrame
    matches: pd.DataFrame


class GroundTruthEvaluator:
    """Scores sampled ground-truth annotations against automated successful events.

    Only the annotated events are scored; unmatched automated events are not counted as
    false positives because the annotation files are not exhaustive.
    """

    def __init__(self, track_col: str, frame_col: str, settings: dict):
        """Store column names and matching settings.

        Args:
            track_col: Track-ID column name.
            frame_col: Frame column name.
            settings: The `ground_truth` section of the config.
        """
        self.track_col = track_col
        self.frame_col = frame_col
        self.tolerance = int(settings["match_window_frames"])
        self.gt_frame = settings["frame_column"]
        self.gt_y = settings["y_column"]
        self.gt_x = settings["x_column"]

    def map_to_tracks(
        self,
        annotations: pd.DataFrame,
        segmentation: np.ndarray,
        tracks: pd.DataFrame,
    ) -> pd.DataFrame:
        """Link each annotation to the track IDs that own its label at that frame.

        Args:
            annotations: Annotation points (frame, y, x).
            segmentation: TYX label stack.
            tracks: Per-observation table with track, frame, and label columns.

        Returns:
            Annotations with `gt_id`, `gt_frame`, `label_id`, and a `track_ids` set.
        """
        frame_col, track_col = self.frame_col, self.track_col
        annotations = annotations.copy().reset_index(drop=True)
        annotations["gt_id"] = np.arange(len(annotations))
        annotations["gt_frame"] = pd.to_numeric(annotations[self.gt_frame], errors="coerce").round()
        y_coord = pd.to_numeric(annotations[self.gt_y], errors="coerce").round()
        x_coord = pd.to_numeric(annotations[self.gt_x], errors="coerce").round()

        frame_count, height, width = segmentation.shape
        valid = (
            annotations["gt_frame"].notna().to_numpy()
            & y_coord.notna().to_numpy()
            & x_coord.notna().to_numpy()
        )
        frame_idx = np.zeros(len(annotations), dtype=int)
        y_idx = np.zeros(len(annotations), dtype=int)
        x_idx = np.zeros(len(annotations), dtype=int)
        frame_idx[valid] = annotations.loc[valid, "gt_frame"].astype(int)
        y_idx[valid] = y_coord.loc[valid].astype(int)
        x_idx[valid] = x_coord.loc[valid].astype(int)
        valid &= (
            (frame_idx >= 0) & (frame_idx < frame_count)
            & (y_idx >= 0) & (y_idx < height)
            & (x_idx >= 0) & (x_idx < width)
        )

        annotations["label_id"] = 0
        annotations.loc[valid, "label_id"] = segmentation[frame_idx[valid], y_idx[valid], x_idx[valid]].astype(int)

        keys = annotations.loc[annotations["label_id"] > 0, ["gt_id", "gt_frame", "label_id"]].copy()
        keys["gt_frame"] = keys["gt_frame"].astype(int)

        lookup = tracks[[frame_col, LABEL_COL, track_col]].dropna().copy()
        for column in (frame_col, LABEL_COL):
            lookup[column] = pd.to_numeric(lookup[column], errors="coerce").round()
        lookup[track_col] = pd.to_numeric(lookup[track_col], errors="coerce")
        lookup = lookup.dropna()
        lookup[frame_col] = lookup[frame_col].astype(int)
        lookup[LABEL_COL] = lookup[LABEL_COL].astype(int)
        lookup = lookup[lookup[frame_col].isin(keys["gt_frame"].unique())].drop_duplicates()

        mapped = keys.merge(
            lookup, left_on=["gt_frame", "label_id"], right_on=[frame_col, LABEL_COL], how="left"
        )
        tracks_by_gt = (
            mapped.dropna(subset=[track_col]).groupby("gt_id")[track_col].agg(lambda values: set(values.tolist()))
        )
        annotations["track_ids"] = annotations["gt_id"].map(tracks_by_gt)
        annotations["track_ids"] = annotations["track_ids"].map(lambda v: v if isinstance(v, set) else set())
        return annotations

    def match(self, ground_truth: pd.DataFrame, automated: pd.DataFrame) -> list[tuple[int, int, int]]:
        """One-to-one match same-track events within the inclusive frame tolerance.

        Args:
            ground_truth: Output of `map_to_tracks`.
            automated: Automated events with track and frame columns.

        Returns:
            Tuples of (ground-truth row, automated row, absolute frame difference).
        """
        if len(ground_truth) == 0 or len(automated) == 0:
            return []

        auto_tracks = automated[self.track_col].to_numpy()
        auto_frames = automated[self.frame_col].to_numpy(dtype=int)
        high_cost = 1_000_000.0
        costs = np.full((len(ground_truth), len(automated)), high_cost, dtype=float)
        valid_edges = np.zeros(costs.shape, dtype=bool)

        for gt_index, gt in ground_truth.reset_index(drop=True).iterrows():
            if not gt["track_ids"] or pd.isna(gt["gt_frame"]):
                continue
            deltas = np.abs(auto_frames - int(gt["gt_frame"]))
            valid = np.isin(auto_tracks, list(gt["track_ids"])) & (deltas <= self.tolerance)
            valid_edges[gt_index, valid] = True
            costs[gt_index, valid] = deltas[valid]

        rows, cols = linear_sum_assignment(costs)
        return [
            (int(r), int(c), int(costs[r, c]))
            for r, c in zip(rows, cols)
            if valid_edges[r, c]
        ]

    def evaluate_dataset(
        self,
        dataset: str,
        condition: str,
        segmentation: np.ndarray,
        classified: pd.DataFrame,
        events: pd.DataFrame,
        annotations: dict[str, pd.DataFrame],
    ) -> tuple[list[dict], list[dict]]:
        """Evaluate appearance and disappearance annotations for one dataset.

        Args:
            dataset: Dataset name.
            condition: Condition name.
            segmentation: TYX label stack.
            classified: Per-observation table.
            events: Event summary from the classifier.
            annotations: Annotation tables keyed by `appearance` / `disappearance`.

        Returns:
            Summary rows and per-annotation match rows.
        """
        summary_rows, match_rows = [], []
        for event_type, event_class in EVENT_TYPES.items():
            gt = self.map_to_tracks(annotations[event_type], segmentation, classified)
            automated = (
                events.loc[events["event_class"] == event_class, [self.track_col, self.frame_col]]
                .dropna()
                .drop_duplicates()
                .reset_index(drop=True)
            )
            if len(automated):
                automated[self.frame_col] = automated[self.frame_col].astype(int)

            pairs = self.match(gt, automated)
            true_positives = len(pairs)
            total = len(gt)
            false_negatives = total - true_positives
            summary_rows.append({
                "Dataset": dataset,
                "Condition": condition,
                "event_type": event_type,
                "ground_truth_events": total,
                "ground_truth_linked_to_track": int(gt["track_ids"].map(bool).sum()),
                "true_positives": true_positives,
                "false_negatives": false_negatives,
                "true_positive_rate": true_positives / total if total else np.nan,
                "false_negative_rate": false_negatives / total if total else np.nan,
            })

            matched = {gt_i: (auto_i, delta) for gt_i, auto_i, delta in pairs}
            for gt_index, row in gt.reset_index(drop=True).iterrows():
                match = matched.get(gt_index)
                match_rows.append({
                    "Dataset": dataset,
                    "Condition": condition,
                    "event_type": event_type,
                    "gt_id": row["gt_id"],
                    "gt_frame": row["gt_frame"],
                    "label_id": row["label_id"],
                    "track_ids": sorted(row["track_ids"]),
                    "matched": match is not None,
                    "automated_frame": int(automated.iloc[match[0]][self.frame_col]) if match else np.nan,
                    "frame_delta": match[1] if match else np.nan,
                })
        return summary_rows, match_rows

    @staticmethod
    def pool_by_condition(per_dataset: pd.DataFrame) -> pd.DataFrame:
        """Pool per-dataset counts by condition and event type.

        Args:
            per_dataset: Per-dataset summary table.

        Returns:
            Pooled counts with TP/FN rates.
        """
        pooled = (
            per_dataset.groupby(["Condition", "event_type"])
            .agg(
                ground_truth_events=("ground_truth_events", "sum"),
                ground_truth_linked_to_track=("ground_truth_linked_to_track", "sum"),
                true_positives=("true_positives", "sum"),
                false_negatives=("false_negatives", "sum"),
            )
            .reset_index()
        )
        pooled["true_positive_rate"] = pooled["true_positives"] / pooled["ground_truth_events"]
        pooled["false_negative_rate"] = pooled["false_negatives"] / pooled["ground_truth_events"]
        return pooled
