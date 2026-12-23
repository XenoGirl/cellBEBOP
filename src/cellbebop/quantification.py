"""Track-based appearances and disappearances, step 1: changes in nuclear area and intensity.

Methods section "Quantification of successful appearances and disappearances":
a nucleus entering the basal layer from above appears in the max projection
by growing in segmented area and H2B-RFP intensity within a few minutes, and a
nucleus leaving it shrinks and fades. Per tracked nucleus, this module

1. takes area and mean intensity from the TrackMate spot table and finds the
   nucleus label under each spot,
2. removes tracks shorter than 5 frames,
3. fills gaps in a track by linear interpolation and smooths with a 3-frame
   moving average,
4. divides each value by the value 5 frames (5 min) earlier
   (``area_ratio``, ``intensity_ratio``).
"""
from __future__ import annotations

import logging
from typing import Mapping

import numpy as np
import pandas as pd

from .progress import progress_bar

logger = logging.getLogger(__name__)

LABEL_COL = "LABEL_INT"
AREA_SMOOTHED_COL = "area_smoothed"
INTENSITY_SMOOTHED_COL = "intensity_smoothed"
AREA_RATIO_COL = "area_ratio"
INTENSITY_RATIO_COL = "intensity_ratio"


class TrackQuantifier:
    """Computes smoothed area and intensity of every tracked nucleus and their change ratios.

    Use :meth:`prepare` on the raw TrackMate table, then :meth:`quantify`.
    """

    def __init__(
        self,
        columns: Mapping[str, str],
        min_track_length: int = 5,
        smoothing_window: int = 3,
        ratio_lag_frames: int = 5,
        show_progress: bool = True,
    ):
        """Store quantification parameters.

        Args:
            columns: Column-name mapping from the config.
            min_track_length: Minimum number of distinct frames for a track to be kept.
            smoothing_window: Centered rolling-mean window (frames).
            ratio_lag_frames: Frame offset for the change ratio.
            show_progress: Show a progress bar over tracks.
        """
        self.columns = dict(columns)
        self.min_track_length = min_track_length
        self.smoothing_window = smoothing_window
        self.ratio_lag_frames = ratio_lag_frames
        self.show_progress = show_progress

    def prepare(self, tracks: pd.DataFrame, xy_pixel_size_um: float) -> pd.DataFrame:
        """Convert physical coordinates to pixels and coerce numeric columns.

        Args:
            tracks: Raw spot table.
            xy_pixel_size_um: Pixel size used to convert micrometres to pixels.

        Returns:
            Cleaned table with integer track/frame columns and pixel coordinates.
        """
        c = self.columns
        df = tracks.copy()
        df[c["x_px"]] = df[c["x_um"]].astype(float) / xy_pixel_size_um
        df[c["y_px"]] = df[c["y_um"]].astype(float) / xy_pixel_size_um

        numeric = [c[key] for key in ("track", "frame", "y_px", "x_px", "area", "intensity") if c[key] in df.columns]
        df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
        df = df.dropna(subset=[c["track"], c["frame"], c["y_px"], c["x_px"]]).copy()
        df[c["track"]] = df[c["track"]].astype(int)
        df[c["frame"]] = df[c["frame"]].astype(int)
        return df

    def quantify(
        self,
        prepared: pd.DataFrame,
        segmentation: np.ndarray,
        dataset: str,
        condition: str,
    ) -> pd.DataFrame:
        """Find the nucleus label of every spot and compute the change ratios per track.

        Spots that fall on background are dropped, then tracks with fewer than
        ``min_track_length`` frames. The ratio at frame t is the smoothed value at
        t divided by the smoothed value at t - ``ratio_lag_frames`` (NaN for the
        first frames of a track).

        Args:
            prepared: Output of `prepare`.
            segmentation: TYX label stack.
            dataset: Dataset name written to the `Dataset` column.
            condition: Condition name written to the `Condition` column.

        Returns:
            One row per observed spot with labels, smoothed values, and ratios.
        """
        c = self.columns
        track, frame = c["track"], c["frame"]
        frame_count, height, width = segmentation.shape

        df = prepared[(prepared[frame] >= 0) & (prepared[frame] < frame_count)].copy()
        t_idx = df[frame].to_numpy()
        y_idx = np.clip(df[c["y_px"]].round().astype(int).to_numpy(), 0, height - 1)
        x_idx = np.clip(df[c["x_px"]].round().astype(int).to_numpy(), 0, width - 1)
        df[LABEL_COL] = segmentation[t_idx, y_idx, x_idx]
        df = df[df[LABEL_COL] > 0].copy()

        track_lengths = df.groupby(track)[frame].nunique()
        valid_tracks = track_lengths[track_lengths >= self.min_track_length].index
        df = df[df[track].isin(valid_tracks)]
        if df.empty:
            logger.warning("%s: no tracks survived label mapping and length filtering.", dataset)
            return pd.DataFrame()

        groups = df.groupby(track)
        groups = progress_bar(groups, self.show_progress, f"Quantifying {dataset}",
                              total=df[track].nunique(), unit="track")
        subsets = [self._quantify_track(track_id, grp) for track_id, grp in groups]

        result = pd.concat(subsets, ignore_index=True)
        result["Dataset"] = dataset
        result["Condition"] = condition
        return result

    def _quantify_track(self, track_id: int, grp: pd.DataFrame) -> pd.DataFrame:
        c = self.columns
        track, frame = c["track"], c["frame"]
        grp = grp.sort_values(frame)

        # Fill gaps so the lag is measured in frames, not observations
        full_frames = pd.DataFrame({frame: np.arange(int(grp[frame].min()), int(grp[frame].max()) + 1)})
        merged = full_frames.merge(grp, on=frame, how="left")
        merged[track] = track_id

        for source, smoothed, ratio in (
            (c["area"], AREA_SMOOTHED_COL, AREA_RATIO_COL),
            (c["intensity"], INTENSITY_SMOOTHED_COL, INTENSITY_RATIO_COL),
        ):
            interpolated = merged[source].interpolate(method="linear")
            merged[smoothed] = interpolated.rolling(
                window=self.smoothing_window, center=True, min_periods=1
            ).mean()
            merged[ratio] = merged[smoothed] / merged[smoothed].shift(self.ratio_lag_frames)

        observed = merged[merged[LABEL_COL].notna()].copy()
        observed[LABEL_COL] = observed[LABEL_COL].astype(int)
        observed[frame] = observed[frame].astype(int)
        return observed
