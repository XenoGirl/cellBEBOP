"""Track-based appearances and disappearances, step 3: classification of candidates along each track.

Candidates in consecutive frames of a track form one event. Each event is
classified with the following rules (windows of 10 frames by default), so that
an event is recorded only once per cell and only at track starts or ends:

* **fluctuating**: an appearance and a disappearance of the same track lie
  within 10 frames of each other (the nucleus briefly grows and shrinks back);
* **successful appearance**: starts within 10 frames of the track start, the
  track continues for at least 10 more frames, and no disappearance follows
  within those 10 frames;
* **successful disappearance**: the track ends within 10 frames of the event
  and no appearance follows before the track ends;
* otherwise **unsuccessful** appearance or disappearance.

Only the first successful appearance and the last successful disappearance of
a track are kept. Appearances are timed at the first frame of the event,
disappearances at the last.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .progress import progress_bar

CLASSIFIED_EVENT_CODES = {
    "successful appearance": 1,
    "successful disappearance": 2,
    "fluctuating": 3,
    "unsuccessful appearance": 4,
    "unsuccessful disappearance": 5,
}


def group_consecutive_events(event_frames: list[int]) -> list[dict]:
    """Group adjacent frames into contiguous event clusters.

    Args:
        event_frames: Frames at which an event flag is set.

    Returns:
        List of dicts with `start`, `last`, and `frames` per cluster.
    """
    if not event_frames:
        return []

    event_frames = sorted(set(event_frames))
    groups = []
    current = [event_frames[0]]
    for frame in event_frames[1:]:
        if frame == current[-1] + 1:
            current.append(frame)
        else:
            groups.append({"start": current[0], "last": current[-1], "frames": current})
            current = [frame]
    groups.append({"start": current[0], "last": current[-1], "frames": current})
    return groups


class TrackEventClassifier:
    """Classifies the candidate events of every track (see the module description for the rules)."""

    def __init__(self, columns: Mapping[str, str], windows: Mapping[str, int],
                 show_progress: bool = False):
        """Store column names and window sizes.

        Args:
            columns: Tracking column names from the config.
            windows: The `classification` section of the config.
            show_progress: Show a progress bar over tracks.
        """
        self.show_progress = show_progress
        self.track_col = columns["track"]
        self.frame_col = columns["frame"]
        self.start_window = windows["appearance_track_start_window"]
        self.survival_window = windows["appearance_survival_window"]
        self.fluctuation_window = windows["fluctuation_window"]
        self.end_window = windows["disappearance_end_window"]

    def classify(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Classify every event cluster; keep one successful appearance and one successful disappearance per track.

        Appearances are timed at the first frame of a cluster, disappearances at the last.
        Fluctuating and unsuccessful clusters are always retained.

        Args:
            df: Gated table with `is_appearance` and `is_disappearance`.

        Returns:
            The table with `event_class` and `classified_event_code` columns, and the
            event summary (track, frame, event_type, event_class).
        """
        track_col, frame_col = self.track_col, self.frame_col
        df = df.sort_values([track_col, frame_col]).copy()
        records = []

        groups = progress_bar(df.groupby(track_col), self.show_progress, "Classifying events",
                              total=df[track_col].nunique(), unit="track")
        for track_id, group in groups:
            track_start, track_end = group[frame_col].min(), group[frame_col].max()
            app_clusters = group_consecutive_events(group.loc[group["is_appearance"], frame_col].tolist())
            disapp_clusters = group_consecutive_events(group.loc[group["is_disappearance"], frame_col].tolist())
            app_starts = [cluster["start"] for cluster in app_clusters]
            disapp_ends = [cluster["last"] for cluster in disapp_clusters]

            for frame in app_starts:
                label = self._appearance_class(frame, track_start, track_end, disapp_ends)
                records.append((track_id, frame, "appearance", label))
            for frame in disapp_ends:
                label = self._disappearance_class(frame, track_end, app_starts)
                records.append((track_id, frame, "disappearance", label))

        columns = [track_col, frame_col, "event_type", "event_class"]
        if not records:
            df["event_class"] = None
            df["classified_event_code"] = np.uint8(0)
            return df, pd.DataFrame(columns=columns)

        events = pd.DataFrame(records, columns=columns)
        events = self._keep_one_successful_per_track(events)

        lookup = events[[track_col, frame_col, "event_class"]].drop_duplicates([track_col, frame_col])
        df = df.merge(lookup, on=[track_col, frame_col], how="left")
        df["classified_event_code"] = (
            df["event_class"].map(CLASSIFIED_EVENT_CODES).fillna(0).astype(np.uint8)
        )
        return df, events

    def _appearance_class(self, frame: int, track_start: int, track_end: int, disapp_ends: list[int]) -> str:
        if any(abs(end - frame) <= self.fluctuation_window for end in disapp_ends):
            return "fluctuating"
        starts_near = abs(frame - track_start) <= self.start_window
        survives = track_end >= frame + self.survival_window
        no_later_disappearance = not any(
            frame < end <= frame + self.survival_window for end in disapp_ends
        )
        if starts_near and survives and no_later_disappearance:
            return "successful appearance"
        return "unsuccessful appearance"

    def _disappearance_class(self, frame: int, track_end: int, app_starts: list[int]) -> str:
        if any(abs(start - frame) <= self.fluctuation_window for start in app_starts):
            return "fluctuating"
        ends_near = track_end <= frame + self.end_window
        no_later_appearance = not any(frame < start <= track_end for start in app_starts)
        if ends_near and no_later_appearance:
            return "successful disappearance"
        return "unsuccessful disappearance"

    def _keep_one_successful_per_track(self, events: pd.DataFrame) -> pd.DataFrame:
        track_col, frame_col = self.track_col, self.frame_col
        first_appearance = events[events["event_class"] == "successful appearance"].groupby(track_col)[frame_col].idxmin()
        last_disappearance = events[events["event_class"] == "successful disappearance"].groupby(track_col)[frame_col].idxmax()
        keep = set(first_appearance) | set(last_disappearance)

        other = events[~events["event_class"].isin(["successful appearance", "successful disappearance"])]
        combined = pd.concat([other, events.loc[sorted(keep)]], ignore_index=True)
        return combined.sort_values([track_col, frame_col]).reset_index(drop=True)
