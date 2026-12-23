"""Label-stack painting (colorization, one-hot events), TIFF export, and optional napari viewers."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import tifffile as tiff

from .quantification import AREA_RATIO_COL, INTENSITY_RATIO_COL, LABEL_COL

logger = logging.getLogger(__name__)

METRIC_COLUMNS = (AREA_RATIO_COL, INTENSITY_RATIO_COL)
EVENT_STACK_COLUMNS = {
    "gated_events": "gated_event_code",
    "classified_events": "classified_event_code",
}


def paint_label_values(
    segmentation: np.ndarray,
    table: pd.DataFrame,
    value_col: str,
    dtype: type = np.float32,
    frame_col: str = "FRAME",
    label_col: str = LABEL_COL,
) -> np.ndarray:
    """Paint each segmentation label with a per-frame value from a table.

    Args:
        segmentation: TYX label stack.
        table: Rows with frame, label, and value columns.
        value_col: Column holding the value to paint.
        dtype: Output dtype (`np.float32` for metrics, `np.uint8` for event codes).
        frame_col: Frame column name.
        label_col: Label column name.

    Returns:
        TYX array; unmeasured labels and background are 0.
    """
    stack = np.zeros(segmentation.shape, dtype=dtype)
    valid = table[[frame_col, label_col, value_col]].dropna()
    for frame, rows in valid.groupby(valid[frame_col].astype(int)):
        if not 0 <= frame < segmentation.shape[0]:
            continue
        mask = segmentation[frame].astype(np.int64)
        top = int(mask.max())
        if top <= 0:
            continue

        lookup = np.zeros(top + 1, dtype=dtype)
        labels = rows[label_col].to_numpy(dtype=np.int64)
        values = rows[value_col].to_numpy(dtype=dtype)
        in_bounds = (labels >= 0) & (labels <= top)
        lookup[labels[in_bounds]] = values[in_bounds]
        stack[frame] = lookup[mask]
    return stack


def save_stack(path: str | Path, array: np.ndarray) -> Path:
    """Write a TYX stack as an ImageJ-compatible TIFF.

    Args:
        path: Output path (parent folders are created).
        array: TYX array.

    Returns:
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tiff.imwrite(path, array, imagej=True, metadata={"axes": "TYX"})
    return path


class StackExporter:
    """Builds and optionally saves colorized-ratio and one-hot event stacks."""

    def __init__(self, frame_col: str = "FRAME"):
        """Store the frame column name.

        Args:
            frame_col: Frame column name.
        """
        self.frame_col = frame_col

    def metric_stacks(self, segmentation: np.ndarray, classified: pd.DataFrame) -> dict[str, np.ndarray]:
        """Paint the area and intensity change ratios onto the labels.

        Args:
            segmentation: TYX label stack.
            classified: Per-observation table.

        Returns:
            Float32 stacks keyed by metric column name.
        """
        return {
            metric: paint_label_values(segmentation, classified, metric, np.float32, self.frame_col)
            for metric in METRIC_COLUMNS
            if metric in classified.columns
        }

    def event_stacks(self, segmentation: np.ndarray, classified: pd.DataFrame) -> dict[str, np.ndarray]:
        """Paint one-hot event codes onto the labels.

        `gated_events`: 1 appearance, 2 disappearance (before track classification).
        `classified_events`: 1 successful appearance, 2 successful disappearance,
        3 fluctuating, 4 unsuccessful appearance, 5 unsuccessful disappearance.

        Args:
            segmentation: TYX label stack.
            classified: Per-observation table.

        Returns:
            Uint8 stacks keyed by `gated_events` / `classified_events`.
        """
        return {
            name: paint_label_values(segmentation, classified, column, np.uint8, self.frame_col)
            for name, column in EVENT_STACK_COLUMNS.items()
            if column in classified.columns
        }

    def save(
        self,
        directory: str | Path,
        dataset: str,
        segmentation: np.ndarray,
        classified: pd.DataFrame,
        colorized: bool,
        one_hot: bool,
    ) -> list[Path]:
        """Write the requested stacks for one dataset.

        Args:
            directory: Output folder.
            dataset: Dataset name used in file names.
            segmentation: TYX label stack.
            classified: Per-observation table.
            colorized: Save the area/intensity ratio stacks.
            one_hot: Save the gated and classified event stacks.

        Returns:
            Paths of the written files.
        """
        directory = Path(directory)
        written = []
        if colorized:
            for name, stack in self.metric_stacks(segmentation, classified).items():
                written.append(save_stack(directory / f"{dataset}_{name}.tif", stack))
        if one_hot:
            for name, stack in self.event_stacks(segmentation, classified).items():
                written.append(save_stack(directory / f"{dataset}_{name}.tif", stack))
        for path in written:
            logger.info("Saved %s", path)
        return written


def show_event_stacks(
    segmentation: np.ndarray,
    stacks: Mapping[str, np.ndarray],
    title: str = "Events",
    run: bool = True,
):
    """Open event label stacks in napari (requires the `napari` extra).

    Args:
        segmentation: TYX label stack shown as a hidden reference layer.
        stacks: Event stacks keyed by layer name.
        title: Viewer title.
        run: Call `napari.run()` after opening.

    Returns:
        The napari viewer.
    """
    import napari

    viewer = napari.Viewer(title=title)
    viewer.add_labels(segmentation, name="Segmentation", opacity=0.2, visible=False)
    for name, stack in stacks.items():
        viewer.add_labels(stack, name=name, opacity=0.85)
    if run:
        napari.run()
    return viewer


def show_metric_stacks(
    segmentation: np.ndarray,
    stacks: Mapping[str, np.ndarray],
    title: str = "Change ratios",
    run: bool = True,
):
    """Open colorized ratio stacks in napari (requires the `napari` extra).

    Args:
        segmentation: TYX label stack shown as a hidden reference layer.
        stacks: Ratio stacks keyed by metric name.
        title: Viewer title.
        run: Call `napari.run()` after opening.

    Returns:
        The napari viewer.
    """
    import napari

    viewer = napari.Viewer(title=title)
    viewer.add_labels(segmentation, name="Segmentation", opacity=0.25, visible=False)
    colormaps = {AREA_RATIO_COL: "magma", INTENSITY_RATIO_COL: "viridis"}
    for name, stack in stacks.items():
        viewer.add_image(
            stack,
            name=name,
            colormap=colormaps.get(name, "turbo"),
            contrast_limits=[0.5, 2.0],
            blending="additive",
        )
    if run:
        napari.run()
    return viewer
