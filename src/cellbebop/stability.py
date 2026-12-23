"""Basal nuclear stability, nucleus and membrane object densities, and tissue growth.

This module implements the methods section "Quantification of basal nuclear
stability, nuclear and membrane object densities, and tissue growth".

Inputs per recording:

* the **nucleus label stack** (T, Y, X) from Cellpose, where every nucleus in a
  frame has its own integer label and 0 is background;
* the **membrane label stack** (T, Y, X), where every membrane (cell) object has
  its own label;
* the **division-CNN predictions**: one row per nucleus and frame with its
  centroid (``T, Y, X``) and class probabilities.

Shared definitions:

* **Tissue mask.** In every frame, all membrane-labelled pixels together
  (membrane labels > 0). Its area (pixel count x pixel area) normalizes all
  densities, which are given per 10,000 µm² of mask.
* **Inside the mask.** A nucleus counts as inside if at least one of its
  pixels lies on the mask.
* **Cell fragments.** Nuclei whose fragment probability is > 0.8 (likely dying
  cells) are removed from all analyses here.

Per-frame tables are averaged within 1 h bins per dataset; the notebooks then
report the mean ± SD across datasets of each condition.
"""
from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .gating import label_keys
from .progress import progress_bar

FRAGMENT_COL = "prob_cell_fragments"
METAPHASE_COL = "prob_metaphase"
DAUGHTER_COL = "prob_daughter_cell"
COORDINATE_COLS = ("T", "Y", "X")


def density_suffix(area_per_density_um2: float = 10000) -> str:
    """Column-name suffix of densities, e.g. ``"per_10k_mem_um2"`` for 10,000 µm² of tissue mask."""
    if area_per_density_um2 % 1000 == 0:
        return f"per_{int(area_per_density_um2 // 1000)}k_mem_um2"
    return f"per_{area_per_density_um2:g}_mem_um2"


def labels_at_points(points: pd.DataFrame | None, labels: np.ndarray) -> dict[int, np.ndarray]:
    """Find which segmented nucleus each CNN prediction belongs to.

    Each prediction is placed at its (T, Y, X) centroid; the nucleus label under
    that pixel is taken. Points on background are ignored.

    Args:
        points: Predictions with ``T``, ``Y``, ``X`` columns (pixels).
        labels: Nucleus label stack (T, Y, X).

    Returns:
        For every frame with at least one hit, the array of nucleus labels hit.
    """
    stride = int(labels.max()) + 1
    keys = label_keys(points, labels, stride, *COORDINATE_COLS)
    frames, label_ids = np.divmod(keys, stride)
    grouped: dict[int, np.ndarray] = {}
    for t in np.unique(frames):
        grouped[int(t)] = label_ids[frames == t]
    return grouped


def tissue_mask(membrane_labels: np.ndarray) -> np.ndarray:
    """Binarize the membrane segmentation into the tissue mask (uint8; 1 = tissue, 0 = outside)."""
    return (membrane_labels > 0).astype(np.uint8)


def _area_denominator(membrane_area_px: np.ndarray, pixel_size_um: float, area_per_density_um2: float) -> np.ndarray:
    """Tissue mask area in units of ``area_per_density_um2`` (e.g. multiples of 10,000 µm²)."""
    return membrane_area_px.astype(float) * pixel_size_um ** 2 / area_per_density_um2


def _per_area(counts: pd.Series, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        counts.to_numpy(dtype=float), denominator,
        out=np.full(len(counts), np.nan), where=denominator > 0,
    )


def _check_inputs(nuclei_labels: np.ndarray, membrane_labels: np.ndarray, pixel_size_um: float,
                  area_per_density_um2: float) -> None:
    if nuclei_labels.ndim != 3:
        raise ValueError("Nucleus labels must have shape (T, Y, X).")
    if membrane_labels.shape != nuclei_labels.shape:
        raise ValueError(
            f"Nucleus and membrane labels must have the same shape; got {nuclei_labels.shape} "
            f"and {membrane_labels.shape}."
        )
    for name, array in (("Nucleus", nuclei_labels), ("Membrane", membrane_labels)):
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"{name} labels must be integers.")
        if np.issubdtype(array.dtype, np.signedinteger) and array.min() < 0:
            raise ValueError(f"{name} labels must be non-negative.")
    if pixel_size_um <= 0 or area_per_density_um2 <= 0:
        raise ValueError("pixel_size_um and area_per_density_um2 must be positive.")


@dataclass
class StabilityResult:
    """Output of :func:`classify_stability`.

    Attributes:
        frames: One row per classified frame; see :func:`classify_stability`.
        class_labels: (T, Y, X) uint8 map (1 = stable basal, 2 = flickering,
            0 = background or not classified), or ``None`` if not requested.
        intensity_cutoffs: Lower and upper intensity gate, or (nan, nan) if the
            optional intensity gate was not used.
    """

    frames: pd.DataFrame
    class_labels: np.ndarray | None
    intensity_cutoffs: tuple[float, float]


def classify_stability(
    nuclei_labels: np.ndarray,
    membrane_labels: np.ndarray,
    predictions: pd.DataFrame,
    pixel_size_um: float,
    window: int = 2,
    fragment_threshold: float = 0.8,
    division_threshold: float = 0.8,
    daughter_threshold: float = 0.8,
    area_per_density_um2: float = 10000,
    intensity_image: np.ndarray | None = None,
    intensity_percentiles: tuple[float, float] = (5, 95),
    return_class_labels: bool = False,
    verbose: bool = False,
) -> StabilityResult:
    """Classify every nucleus inside the tissue mask as stable basal or flickering.

    Rationale (paper): nuclei in the basal layer are segmented consistently and
    move little between consecutive frames (1 min apart), whereas nuclei above
    the basal layer are segmented inconsistently and appear and disappear.

    For each frame t, a nucleus inside the tissue mask is **stable basal** if it
    overlaps, by at least one pixel, a non-fragment nucleus in every frame
    t-2, t-1, t+1 and t+2 (for ``window=2``), and **flickering** otherwise.
    Overlap is tested against any nucleus, not necessarily the same track.

    Exceptions and exclusions:

    * Cell fragments (fragment probability > ``fragment_threshold``) are removed
      from every frame before testing overlap, so they neither are classified
      nor count as overlap partners.
    * A division interrupts the overlap. Nuclei hit by a metaphase or daughter
      prediction (probability > ``division_threshold`` / ``daughter_threshold``)
      that fail the test are therefore counted as stable basal.
    * The first and last ``window`` frames cannot be tested and are not classified.
    * Nuclei with no pixel on the tissue mask are not classified (counted in
      ``outside_membrane_cells``), but still count as overlap partners.

    Optional intensity gate (off in the paper): if ``intensity_image`` is given,
    stable nuclei whose mean intensity lies outside ``intensity_percentiles`` of
    all non-fragment nuclei inside the mask (whole movie) are removed from the
    stable class.

    Args:
        nuclei_labels: Nucleus label stack (T, Y, X).
        membrane_labels: Membrane label stack (T, Y, X), same shape.
        predictions: Division-CNN predictions with ``T, Y, X`` and probability columns.
        pixel_size_um: Pixel size in µm.
        window: Number of frames tested before and after t (2 in the paper).
        fragment_threshold: Fragment probability above which a nucleus is removed.
        division_threshold: Metaphase probability above which a failing nucleus is kept as stable.
        daughter_threshold: Daughter-cell probability above which a failing nucleus is kept as stable.
        area_per_density_um2: Area unit of densities (10,000 µm²).
        intensity_image: Nuclear channel (T, Y, X) for the optional intensity gate.
        intensity_percentiles: Lower and upper percentile of the intensity gate.
        return_class_labels: Also return a (T, Y, X) map of the classes, e.g. to view in napari.
        verbose: Show a progress bar over the frames.

    Returns:
        :class:`StabilityResult`. Its ``frames`` table has, per classified frame ``T``:
        ``stable_cells`` and ``unstable_cells`` (flickering) counts,
        ``division_daughter_reclassified_stable`` (included in ``stable_cells``),
        ``stable_gated_out`` (removed by the intensity gate), ``outside_membrane_cells``,
        ``membrane_area`` (pixels), ``membrane_area_um2``, and the densities
        ``stable_per_10k_mem_um2`` and ``unstable_per_10k_mem_um2``.
    """
    _check_inputs(nuclei_labels, membrane_labels, pixel_size_um, area_per_density_um2)
    w = int(window)
    if w < 1:
        raise ValueError("window must be at least 1.")
    n_frames = nuclei_labels.shape[0]
    if n_frames < 2 * w + 1:
        raise ValueError(f"At least {2 * w + 1} frames are needed for window={w}.")
    use_gate = intensity_image is not None
    if use_gate and intensity_image.shape != nuclei_labels.shape:
        raise ValueError("intensity_image must have the same shape as the labels.")

    suffix = density_suffix(area_per_density_um2)
    n_bins = int(nuclei_labels.max()) + 1
    classified_frames = range(w, n_frames - w)
    membrane_area = np.array([np.count_nonzero(membrane_labels[t]) for t in range(n_frames)], dtype=np.int64)

    fragments = labels_at_points(predictions[predictions[FRAGMENT_COL] > fragment_threshold], nuclei_labels)
    dividing = pd.concat([
        predictions[predictions[METAPHASE_COL] > division_threshold],
        predictions[predictions[DAUGHTER_COL] > daughter_threshold],
    ])
    dividing = labels_at_points(dividing, nuclei_labels)

    # Lookup table that sets fragment labels to 0 in one vectorized step.
    identity = np.arange(n_bins, dtype=np.int64)

    def without_fragments(t: int) -> np.ndarray:
        frame = nuclei_labels[t].astype(np.int64, copy=False)
        excluded = fragments.get(t)
        if excluded is None:
            return frame
        identity[excluded] = 0
        cleaned = identity[frame]
        identity[excluded] = excluded
        return cleaned

    def overlaps(current: np.ndarray, neighbour: np.ndarray) -> np.ndarray:
        """Per label of ``current``: True if any of its pixels is a nucleus in ``neighbour``."""
        hit = np.zeros(n_bins, dtype=bool)
        hit[current[(current > 0) & (neighbour > 0)]] = True
        return hit

    stable_by_frame, unstable_by_frame, stable_intensity = {}, {}, {}
    outside_by_frame, reclassified_by_frame, all_intensities = {}, {}, []

    # Sliding window of 2w + 1 fragment-free frames; the centre is frame t.
    frames_window = deque((without_fragments(i) for i in range(2 * w)), maxlen=2 * w + 1)
    for t in progress_bar(classified_frames, verbose, "Classifying stability", unit="frame"):
        frames_window.append(without_fragments(t + w))
        current = frames_window[w]
        flat = current.ravel()
        pixel_counts = np.bincount(flat, minlength=n_bins)
        present = pixel_counts > 0
        present[0] = False

        inside = np.zeros(n_bins, dtype=bool)
        inside[flat[membrane_labels[t].ravel() > 0]] = True
        inside &= present
        outside_by_frame[t] = int(np.count_nonzero(present & ~inside))

        stable = inside.copy()
        for i, neighbour in enumerate(frames_window):
            if i != w:
                stable &= overlaps(current, neighbour)
        unstable = inside & ~stable

        reclassified = np.zeros(n_bins, dtype=bool)
        if t in dividing:
            reclassified[dividing[t]] = True
            reclassified &= unstable
            stable |= reclassified
            unstable &= ~reclassified
        reclassified_by_frame[t] = int(np.count_nonzero(reclassified))

        stable_by_frame[t] = np.flatnonzero(stable)
        unstable_by_frame[t] = np.flatnonzero(unstable)

        if use_gate:
            sums = np.bincount(flat, weights=intensity_image[t].ravel(), minlength=n_bins)
            mean_intensity = np.full(n_bins, np.nan)
            np.divide(sums, pixel_counts, out=mean_intensity, where=present)
            all_intensities.append(mean_intensity[inside])
            stable_intensity[t] = mean_intensity[stable_by_frame[t]]

    cutoffs = (np.nan, np.nan)
    if use_gate:
        pooled = np.concatenate(all_intensities)
        pooled = pooled[np.isfinite(pooled)]
        if pooled.size:
            cutoffs = tuple(float(v) for v in np.percentile(pooled, intensity_percentiles))
        else:
            warnings.warn("No finite nucleus intensities; no nucleus passes the intensity gate.", stacklevel=2)

    class_labels = np.zeros(nuclei_labels.shape, dtype=np.uint8) if return_class_labels else None
    class_lookup = np.zeros(n_bins, dtype=np.uint8)
    records = []
    for t in classified_frames:
        stable, unstable = stable_by_frame[t], unstable_by_frame[t]
        n_before_gate = stable.size
        if use_gate:
            intensity = stable_intensity[t]
            keep = np.isfinite(intensity) & (intensity >= cutoffs[0]) & (intensity <= cutoffs[1])
            stable = stable[keep]
        if return_class_labels:
            class_lookup[:] = 0
            class_lookup[unstable] = 2
            class_lookup[stable] = 1
            class_labels[t] = class_lookup[nuclei_labels[t]]
        records.append({
            "T": t,
            "stable_cells": stable.size,
            "stable_gated_out": n_before_gate - stable.size,
            "unstable_cells": unstable.size,
            "outside_membrane_cells": outside_by_frame[t],
            "division_daughter_reclassified_stable": reclassified_by_frame[t],
            "membrane_area": membrane_area[t],
        })

    frames = pd.DataFrame(records)
    frames["membrane_area_um2"] = frames["membrane_area"] * pixel_size_um ** 2
    denominator = _area_denominator(frames["membrane_area"].to_numpy(), pixel_size_um, area_per_density_um2)
    frames[f"stable_{suffix}"] = _per_area(frames["stable_cells"], denominator)
    frames[f"unstable_{suffix}"] = _per_area(frames["unstable_cells"], denominator)
    if np.any(denominator == 0):
        warnings.warn("Frames with an empty tissue mask have undefined densities (NaN).", stacklevel=2)
    return StabilityResult(frames, class_labels, cutoffs)


def _hour_bins(frames: pd.DataFrame, frames_per_hour: int, max_frames: int | None) -> pd.DataFrame:
    if frames_per_hour <= 0:
        raise ValueError("frames_per_hour must be positive.")
    frames = frames.copy()
    if max_frames is not None:
        frames = frames[frames["T"] < max_frames]
    frames["hour_bin"] = (frames["T"] // frames_per_hour).astype(int)
    return frames


def hourly_stability(
    frames: pd.DataFrame,
    frames_per_hour: int = 60,
    max_frames: int | None = None,
    area_per_density_um2: float = 10000,
) -> pd.DataFrame:
    """Average the per-frame stable and flickering densities within each 1 h bin.

    The hourly density is the mean of the frame densities, i.e. the typical
    number of stable (or flickering) nuclei per 10,000 µm² at any moment in that
    hour, not a count of distinct cells.

    Args:
        frames: ``frames`` table of :func:`classify_stability`.
        frames_per_hour: Frames per hour (60 at 1 frame/min).
        max_frames: Drop frames from this frame on (analysis window); ``None`` keeps all.
        area_per_density_um2: Area unit used in :func:`classify_stability`.

    Returns:
        One row per ``hour_bin`` (hour 0 = frames 0-59) with the mean densities
        ``stable_per_10k_mem_um2`` and ``unstable_per_10k_mem_um2``, summed
        counts of observations, ``valid_frames`` and ``mean_membrane_area_um2``.
    """
    suffix = density_suffix(area_per_density_um2)
    frames = _hour_bins(frames, frames_per_hour, max_frames)
    return (
        frames.groupby("hour_bin")
        .agg(
            stable_observations=("stable_cells", "sum"),
            stable_gated_out=("stable_gated_out", "sum"),
            unstable_observations=("unstable_cells", "sum"),
            division_daughter_reclassified_stable=("division_daughter_reclassified_stable", "sum"),
            outside_membrane_observations=("outside_membrane_cells", "sum"),
            mean_membrane_area=("membrane_area", "mean"),
            valid_frames=(f"stable_{suffix}", "count"),
            **{f"stable_{suffix}": (f"stable_{suffix}", "mean"),
               f"unstable_{suffix}": (f"unstable_{suffix}", "mean"),
               "mean_membrane_area_um2": ("membrane_area_um2", "mean")},
        )
        .reset_index()
    )


def nucleus_membrane_ratio(
    nuclei_labels: np.ndarray,
    membrane_labels: np.ndarray,
    predictions: pd.DataFrame,
    pixel_size_um: float,
    fragment_threshold: float = 0.8,
    area_per_density_um2: float = 10000,
    verbose: bool = False,
) -> pd.DataFrame:
    """Per frame: ratio of nuclei to membrane objects, object densities and tissue mask area.

    * **Nuclei** are non-fragment nuclei (fragment probability <= ``fragment_threshold``)
      with at least one pixel inside the tissue mask. Dividing and daughter nuclei are included.
    * **Membrane objects** are distinct labels of the membrane segmentation. For
      the ratio, only membrane objects that overlap at least one non-fragment
      nucleus pixel are counted, so that spurious segmentations of either type
      are not counted.
    * **Ratio** = nuclei inside the mask / membrane objects with a nucleus.
      A ratio above 1 means more nuclei than cell outlines in the basal surface,
      e.g. nuclei of cells above the basal layer projected onto it.

    Args:
        nuclei_labels: Nucleus label stack (T, Y, X).
        membrane_labels: Membrane label stack (T, Y, X), same shape.
        predictions: Division-CNN predictions with ``T, Y, X`` and ``prob_cell_fragments``.
        pixel_size_um: Pixel size in µm.
        fragment_threshold: Fragment probability above which a nucleus is removed.
        area_per_density_um2: Area unit of densities (10,000 µm²).
        verbose: Show a progress bar over the frames.

    Returns:
        One row per frame ``T`` with ``nuclei_in_membrane``, ``nuclei_outside_membrane``,
        ``membrane_objects`` (with a nucleus), ``membrane_objects_without_nucleus``,
        ``membrane_objects_total`` (all), ``nucleus_membrane_ratio`` (NaN if no
        membrane object has a nucleus), ``membrane_area`` (pixels),
        ``membrane_area_um2``, and the densities ``nuclei_in_membrane_per_10k_mem_um2``,
        ``membrane_objects_per_10k_mem_um2`` and ``membrane_objects_total_per_10k_mem_um2``.
    """
    _check_inputs(nuclei_labels, membrane_labels, pixel_size_um, area_per_density_um2)
    suffix = density_suffix(area_per_density_um2)
    seg_bins = int(nuclei_labels.max()) + 1
    mem_bins = int(membrane_labels.max()) + 1
    fragments = labels_at_points(predictions[predictions[FRAGMENT_COL] > fragment_threshold], nuclei_labels)

    records = []
    for t in progress_bar(range(nuclei_labels.shape[0]), verbose, "Nucleus/membrane ratio", unit="frame"):
        seg = nuclei_labels[t].ravel().astype(np.int64, copy=False)
        mem = membrane_labels[t].ravel().astype(np.int64, copy=False)
        in_mask = mem > 0

        nuclei = np.zeros(seg_bins, dtype=bool)
        nuclei[seg] = True
        nuclei[0] = False
        if t in fragments:
            nuclei[fragments[t]] = False

        inside = np.zeros(seg_bins, dtype=bool)
        inside[seg[in_mask]] = True
        inside &= nuclei

        membrane = np.zeros(mem_bins, dtype=bool)
        membrane[mem] = True
        membrane[0] = False
        with_nucleus = np.zeros(mem_bins, dtype=bool)
        with_nucleus[mem[nuclei[seg]]] = True
        with_nucleus[0] = False

        n_inside = int(np.count_nonzero(inside))
        n_with_nucleus = int(np.count_nonzero(with_nucleus))
        n_total = int(np.count_nonzero(membrane))
        records.append({
            "T": t,
            "nuclei_in_membrane": n_inside,
            "nuclei_outside_membrane": int(np.count_nonzero(nuclei)) - n_inside,
            "membrane_objects": n_with_nucleus,
            "membrane_objects_without_nucleus": n_total - n_with_nucleus,
            "membrane_objects_total": n_total,
            "nucleus_membrane_ratio": n_inside / n_with_nucleus if n_with_nucleus else np.nan,
            "membrane_area": int(np.count_nonzero(in_mask)),
        })

    frames = pd.DataFrame(records)
    frames["membrane_area_um2"] = frames["membrane_area"] * pixel_size_um ** 2
    denominator = _area_denominator(frames["membrane_area"].to_numpy(), pixel_size_um, area_per_density_um2)
    for column in ("nuclei_in_membrane", "membrane_objects", "membrane_objects_total"):
        frames[f"{column}_{suffix}"] = _per_area(frames[column], denominator)
    if (frames["membrane_objects"] == 0).any():
        warnings.warn("Frames without membrane objects that contain a nucleus have an undefined ratio (NaN).",
                      stacklevel=2)
    return frames


def _growth_in_bin(group: pd.DataFrame, frames_per_hour: int) -> pd.Series:
    valid = group["membrane_area_um2"].notna()
    if valid.sum() < 2:
        return pd.Series({"tissue_growth_per_h": np.nan, "tissue_growth_pct_per_h": np.nan})
    hours = group.loc[valid, "T"].to_numpy(dtype=float) / frames_per_hour
    area = group.loc[valid, "membrane_area_um2"].to_numpy(dtype=float)
    slope = np.polyfit(hours, area, 1)[0]
    mean_area = area.mean()
    return pd.Series({
        "tissue_growth_per_h": slope,
        "tissue_growth_pct_per_h": 100.0 * slope / mean_area if mean_area > 0 else np.nan,
    })


def hourly_ratio_and_growth(
    frames: pd.DataFrame,
    frames_per_hour: int = 60,
    max_frames: int | None = None,
    area_per_density_um2: float = 10000,
) -> pd.DataFrame:
    """Average the ratio and densities per 1 h bin, and calculate the tissue growth rate.

    * Ratio, counts and densities: mean of the frame values in each hour.
    * **Tissue growth** (``tissue_growth_per_h``, µm²/h): slope of a straight-line
      (least-squares) fit of tissue mask area against time over the frames of that
      hour. ``tissue_growth_pct_per_h`` is that slope as a percentage of the mean
      mask area in the hour. The mask is limited to the imaged field
      (1200 x 1200 pixels), so tissue moving out of the field counts as shrinkage.

    Args:
        frames: Output of :func:`nucleus_membrane_ratio`.
        frames_per_hour: Frames per hour (60 at 1 frame/min).
        max_frames: Drop frames from this frame on (analysis window); ``None`` keeps all.
        area_per_density_um2: Area unit used in :func:`nucleus_membrane_ratio`.

    Returns:
        One row per ``hour_bin`` with ``nucleus_membrane_ratio``, the mean counts
        (``mean_*``), the three densities, ``tissue_growth_per_h`` and
        ``tissue_growth_pct_per_h``.
    """
    suffix = density_suffix(area_per_density_um2)
    frames = _hour_bins(frames, frames_per_hour, max_frames)
    aggregations = {
        "mean_nuclei_in_membrane": ("nuclei_in_membrane", "mean"),
        "mean_nuclei_outside_membrane": ("nuclei_outside_membrane", "mean"),
        "mean_membrane_objects": ("membrane_objects", "mean"),
        "mean_membrane_objects_without_nucleus": ("membrane_objects_without_nucleus", "mean"),
        "mean_membrane_objects_total": ("membrane_objects_total", "mean"),
        "valid_frames": ("nucleus_membrane_ratio", "count"),
        "nucleus_membrane_ratio": ("nucleus_membrane_ratio", "mean"),
        "mean_membrane_area": ("membrane_area", "mean"),
        "mean_membrane_area_um2": ("membrane_area_um2", "mean"),
    }
    for column in ("nuclei_in_membrane", "membrane_objects", "membrane_objects_total"):
        aggregations[f"{column}_{suffix}"] = (f"{column}_{suffix}", "mean")
    hourly = frames.groupby("hour_bin").agg(**aggregations)
    growth = frames.groupby("hour_bin")[["T", "membrane_area_um2"]].apply(
        _growth_in_bin, frames_per_hour=frames_per_hour
    )
    return hourly.join(growth).reset_index()
