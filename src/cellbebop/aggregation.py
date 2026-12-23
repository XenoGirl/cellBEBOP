"""Track-based appearances and disappearances, step 4: hourly rates.

Events are counted per 1 h bin (hour 0 = frames 0-59) and divided by the mean
number of non-fragment nuclei per frame in that hour, giving the fraction of
cells that appear (or disappear) per hour. The ratio of successful appearances
to disappearances is calculated per dataset and hour. Across datasets of a
condition, :func:`condition_summary` reports the mean and SD.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

TARGET_CLASSES = ("successful appearance", "successful disappearance", "fluctuating")
CLASS_COLUMNS = TARGET_CLASSES + ("unsuccessful appearance", "unsuccessful disappearance")


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> np.ndarray:
    """Divide element-wise, returning 0 where the denominator is not positive.

    Args:
        numerator: Numerator values.
        denominator: Denominator values.

    Returns:
        Array of ratios.
    """
    num = numerator.to_numpy(dtype=float)
    den = denominator.to_numpy(dtype=float)
    out = np.zeros_like(num)
    np.divide(num, den, out=out, where=den > 0)
    return out


class HourlyAggregator:
    """Bins events per hour and normalizes by the number of non-fragment nuclei."""

    def __init__(self, columns: Mapping[str, str], frames_per_hour: int, max_hours: float | None = None):
        """Store the frame column name, the binning interval and the analysis window.

        Args:
            columns: Tracking column names from the config.
            frames_per_hour: Number of frames in one hour of imaging.
            max_hours: Only hour bins before this hour are reported (paper: 10);
                ``None`` reports all hours.
        """
        self.track_col = columns["track"]
        self.frame_col = columns["frame"]
        self.frames_per_hour = frames_per_hour
        self.max_hours = max_hours

    def _hour(self, frames: pd.Series) -> pd.Series:
        return (frames // self.frames_per_hour).astype(int)

    def _in_window(self, table: pd.DataFrame) -> pd.DataFrame:
        """Drop hour bins outside the analysis window."""
        if self.max_hours is None or table.empty:
            return table.reset_index(drop=True)
        return table[table["hour_bin"] < self.max_hours].reset_index(drop=True)

    def _mean_valid_cells(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mean non-fragment cells per frame, averaged over the frames in each hour."""
        per_frame = df.groupby(self.frame_col)["is_valid_cell"].sum()
        per_frame.index = self._hour(per_frame.index.to_series())
        return per_frame.groupby(level=0).mean().rename_axis("hour_bin").reset_index(name="total_cells")

    def gated_counts(self, gated: pd.DataFrame, dataset: str, condition: str) -> pd.DataFrame:
        """Count gated appearances/disappearances per hour (raw and per valid cell).

        Args:
            gated: Output of `EventGate.gate`.
            dataset: Dataset name.
            condition: Condition name.

        Returns:
            Table indexed by `hour_bin`.
        """
        table = (
            gated.assign(hour_bin=self._hour(gated[self.frame_col]))
            .groupby("hour_bin")
            .agg(
                appearances=("is_appearance", "sum"),
                disappearances=("is_disappearance", "sum"),
            )
            .reset_index()
        )
        table = table.merge(self._mean_valid_cells(gated), on="hour_bin", how="outer")
        table["app_norm"] = safe_ratio(table["appearances"], table["total_cells"])
        table["disapp_norm"] = safe_ratio(table["disappearances"], table["total_cells"])
        table["Dataset"] = dataset
        table["Condition"] = condition
        return self._in_window(table)

    def classified_counts(
        self,
        classified: pd.DataFrame,
        events: pd.DataFrame,
        dataset: str,
        condition: str,
    ) -> pd.DataFrame:
        """Count classified events per hour (raw and per valid cell).

        Args:
            classified: Output of `TrackEventClassifier.classify` (rows).
            events: Event summary from the classifier.
            dataset: Dataset name.
            condition: Condition name.

        Returns:
            Table indexed by `hour_bin` with one column per event class.
        """
        valid = self._mean_valid_cells(classified)
        if events.empty:
            counts = pd.DataFrame({"hour_bin": valid["hour_bin"]})
        else:
            counts = (
                events.assign(hour_bin=self._hour(events[self.frame_col]))
                .groupby(["hour_bin", "event_class"])
                .size()
                .unstack(fill_value=0)
                .reset_index()
            )
            counts.columns.name = None

        table = valid.merge(counts, on="hour_bin", how="left")
        for column in CLASS_COLUMNS:
            if column not in table.columns:
                table[column] = 0
        table[list(CLASS_COLUMNS)] = table[list(CLASS_COLUMNS)].fillna(0).astype(int)

        table["succ_app_norm"] = safe_ratio(table["successful appearance"], table["total_cells"])
        table["succ_disapp_norm"] = safe_ratio(table["successful disappearance"], table["total_cells"])
        table["fluct_norm"] = safe_ratio(table["fluctuating"], table["total_cells"])
        table["Dataset"] = dataset
        table["Condition"] = condition
        return self._in_window(table)

    def fragment_counts(self, prepared_tracks: pd.DataFrame, dataset: str, condition: str) -> pd.DataFrame:
        """Count short track fragments per hour of track start.

        Args:
            prepared_tracks: Output of `TrackQuantifier.prepare`.
            dataset: Dataset name.
            condition: Condition name.

        Returns:
            Table with fragment counts (<5 and <10 frames) per `hour_bin`.
        """
        stats = (
            prepared_tracks.groupby(self.track_col)[self.frame_col]
            .agg(track_length="nunique", start_frame="min")
            .reset_index()
        )
        stats["is_lt_5"] = stats["track_length"] < 5
        stats["is_lt_10"] = stats["track_length"] < 10
        stats["hour_bin"] = self._hour(stats["start_frame"])
        table = (
            stats.groupby("hour_bin")
            .agg(
                count_lt_5=("is_lt_5", "sum"),
                count_lt_10=("is_lt_10", "sum"),
                total_started=("track_length", "count"),
            )
            .reset_index()
        )
        table["Dataset"] = dataset
        table["Condition"] = condition
        return self._in_window(table)

    @staticmethod
    def appearance_disappearance_ratio(classified_hourly: pd.DataFrame) -> pd.DataFrame:
        """Per-dataset hourly ratio of successful appearances to disappearances.

        Args:
            classified_hourly: Concatenated output of `classified_counts`.

        Returns:
            Table with an `appearance_disappearance_ratio` column (NaN if no disappearances).
        """
        table = classified_hourly[
            ["Dataset", "Condition", "hour_bin", "successful appearance", "successful disappearance"]
        ].copy()
        table["appearance_disappearance_ratio"] = (
            table["successful appearance"] / table["successful disappearance"].replace(0, np.nan)
        )
        return table


def condition_summary(table: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Mean and standard deviation across datasets, per condition and hour.

    Each dataset contributes one value per hour, so the SD describes the
    variation between explants, not between cells.

    Args:
        table: Per-dataset hourly table with `Condition` and `hour_bin`.
        columns: Value columns to summarize.

    Returns:
        Table with `<column>_mean`, `<column>_std`, and `<column>_n` columns.
    """
    columns = list(columns)
    aggregations = {}
    for column in columns:
        aggregations[f"{column}_mean"] = (column, "mean")
        aggregations[f"{column}_std"] = (column, "std")
        aggregations[f"{column}_n"] = (column, "count")
    return table.groupby(["Condition", "hour_bin"]).agg(**aggregations).reset_index()
