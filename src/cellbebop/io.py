"""Reading the input files: label stacks, images, TrackMate tables and CNN predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff

from .config import AnalysisConfig, DatasetSpec
from .progress import report


def read_stack(path: str | Path, n_frames: int | None = None, channels: int = 1) -> np.ndarray:
    """Read a time-lapse TIFF, optionally only its first ``n_frames`` time points.

    Reading only the frames that are analysed saves memory: a full 1200 x 1200
    label movie of ~1150 frames needs several GB.

    Args:
        path: TIFF file. Label stacks are (T, Y, X); images are (T, C, Y, X).
        n_frames: Number of time points to read from the start; ``None`` reads all.
        channels: Number of channels per time point (1 for label stacks, 2 for the
            two-channel images). Needed to read a partial image.

    Returns:
        Array of shape (T, Y, X) or (T, C, Y, X).
    """
    with tiff.TiffFile(path) as handle:
        series = handle.series[0]
        total_frames = series.shape[0]
        if n_frames is None or n_frames >= total_frames:
            return series.asarray()
        if series.dataoffset is None:
            # Compressed file (e.g. the published label stacks): one page per
            # frame and channel, read only the pages needed.
            pages = handle.asarray(key=range(n_frames * channels))
            if channels > 1:
                pages = pages.reshape(n_frames, channels, *pages.shape[-2:])
            return pages
    # Uncompressed, contiguous pixel data (including ImageJ files > 4 GB, which
    # have a single page header): memory-map and copy only the frames needed.
    frames = tiff.memmap(path)[:n_frames]
    return frames.astype(frames.dtype.newbyteorder("="))  # ImageJ files are big-endian


class DatasetLoader:
    """Reads the files of one recording as described in the config.

    All label stacks are cut to the analysis window (``analysis_window.max_hours``)
    plus ``extra_frames`` look-ahead frames when ``crop`` is true.
    """

    def __init__(self, config: AnalysisConfig, extra_frames: int = 0, verbose: bool = False):
        """Store the config.

        Args:
            config: Analysis configuration.
            extra_frames: Frames read after the analysis window, for methods that look ahead in time.
            verbose: Print a message before reading each file.
        """
        self.config = config
        self.extra_frames = extra_frames
        self.verbose = verbose

    def _n_frames(self, crop: bool) -> int | None:
        max_frames = self.config.max_frames
        return None if (not crop or max_frames is None) else max_frames + self.extra_frames

    def tracks(self, spec: DatasetSpec) -> pd.DataFrame:
        """Read a TrackMate spot table, dropping the three header rows TrackMate adds.

        Returns:
            One row per tracked nucleus per frame (values are still text until
            :meth:`cellbebop.quantification.TrackQuantifier.prepare` converts them).
        """
        report(f"{spec.name}: reading tracks", self.verbose)
        df = pd.read_csv(spec.tracks_csv, low_memory=False)
        if len(df) and df.iloc[0, 0] == "Label":
            df = df.iloc[3:, :].copy()
        return df

    def segmentation(self, spec: DatasetSpec, crop: bool = False) -> np.ndarray:
        """Read the nucleus label stack (T, Y, X).

        Args:
            spec: Dataset.
            crop: Read only the analysis window (plus ``extra_frames``).
        """
        report(f"{spec.name}: reading nucleus labels", self.verbose)
        stack = read_stack(spec.segmentation, self._n_frames(crop))
        if stack.ndim != 3:
            raise ValueError(f"{spec.segmentation} must be a (T, Y, X) stack; got shape {stack.shape}.")
        return stack

    def membrane_segmentation(self, spec: DatasetSpec, crop: bool = False) -> np.ndarray:
        """Read the membrane label stack (T, Y, X).

        Args:
            spec: Dataset.
            crop: Read only the analysis window (plus ``extra_frames``).
        """
        if spec.membrane_segmentation is None:
            raise ValueError(f"No membrane_segmentation configured for {spec.name}.")
        report(f"{spec.name}: reading membrane labels", self.verbose)
        stack = read_stack(spec.membrane_segmentation, self._n_frames(crop))
        if stack.ndim != 3:
            raise ValueError(f"{spec.membrane_segmentation} must be a (T, Y, X) stack; got {stack.shape}.")
        return stack

    def image(self, spec: DatasetSpec, crop: bool = False, channels: int = 2) -> np.ndarray:
        """Read the two-channel max-projection movie (T, C, Y, X).

        Args:
            spec: Dataset.
            crop: Read only the analysis window (plus ``extra_frames``).
            channels: Number of channels in the file.
        """
        if spec.image is None:
            raise ValueError(f"No image configured for {spec.name}.")
        report(f"{spec.name}: reading movie", self.verbose)
        return read_stack(spec.image, self._n_frames(crop), channels=channels)

    def inference(self, spec: DatasetSpec) -> pd.DataFrame:
        """Read the division-CNN predictions: one row per segmented nucleus and frame.

        Columns include ``T, Y, X`` (frame and centroid in pixels), the predicted
        class and the probability of each class (``prob_cell_fragments``,
        ``prob_metaphase``, ``prob_daughter_cell``, ``prob_normal``).
        """
        report(f"{spec.name}: reading CNN predictions", self.verbose)
        return pd.read_csv(spec.inference_csv)

    @staticmethod
    def annotations(path: str | Path) -> pd.DataFrame:
        """Read manually annotated events saved from napari points (``axis-0/1/2`` = T, Y, X)."""
        return pd.read_csv(path)
