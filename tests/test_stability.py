"""Basal stability, nucleus/membrane ratio, densities and tissue growth on small synthetic movies."""
import numpy as np
import pandas as pd
import pytest
import tifffile as tiff

from cellbebop.io import read_stack
from cellbebop.stability import (
    classify_stability,
    density_suffix,
    hourly_ratio_and_growth,
    hourly_stability,
    nucleus_membrane_ratio,
)

PIXEL = 0.5  # µm, so one pixel is 0.25 µm²; 100 pixels of mask = 25 µm²
PER_CELL_DENSITY = 1 / (100 * PIXEL ** 2 / 10000)  # one nucleus on a 10 x 10 mask, per 10,000 µm²
DENSITY = density_suffix(10000)


def predictions(rows=()):
    """Prediction table with the given (T, Y, X, fragment, metaphase, daughter) rows."""
    columns = ["T", "Y", "X", "prob_cell_fragments", "prob_metaphase", "prob_daughter_cell"]
    return pd.DataFrame(list(rows), columns=columns)


@pytest.fixture()
def movie():
    """Nucleus 1 is present in all 7 frames; nucleus 2 only in frame 3. The whole field is tissue."""
    nuclei = np.zeros((7, 10, 10), dtype=np.uint16)
    nuclei[:, 2:4, 2:4] = 1
    nuclei[3, 6:8, 6:8] = 2
    membrane = np.ones_like(nuclei)
    return nuclei, membrane


def test_density_suffix():
    assert DENSITY == "per_10k_mem_um2"


def test_persistent_nucleus_is_stable_and_brief_one_flickers(movie):
    nuclei, membrane = movie
    result = classify_stability(nuclei, membrane, predictions(), PIXEL, return_class_labels=True)
    frames = result.frames.set_index("T")
    assert frames.index.tolist() == [2, 3, 4]  # first and last 2 frames are not classified
    assert frames["stable_cells"].tolist() == [1, 1, 1]
    assert frames["unstable_cells"].tolist() == [0, 1, 0]
    assert frames.loc[3, f"unstable_{DENSITY}"] == pytest.approx(PER_CELL_DENSITY)
    assert result.class_labels[3, 6, 6] == 2 and result.class_labels[3, 2, 2] == 1
    assert np.isnan(result.intensity_cutoffs[0])


def test_dividing_nucleus_that_fails_overlap_counts_as_stable(movie):
    nuclei, membrane = movie
    result = classify_stability(nuclei, membrane, predictions([(3, 6, 6, 0.0, 0.9, 0.0)]), PIXEL)
    frame = result.frames.set_index("T").loc[3]
    assert (frame["stable_cells"], frame["unstable_cells"]) == (2, 0)
    assert frame["division_daughter_reclassified_stable"] == 1
    # At exactly the threshold (not > 0.8) the nucleus is not reclassified.
    at_threshold = classify_stability(nuclei, membrane, predictions([(3, 6, 6, 0.0, 0.8, 0.0)]), PIXEL)
    assert at_threshold.frames.set_index("T").loc[3, "unstable_cells"] == 1


def test_fragments_are_removed_before_overlap(movie):
    nuclei, membrane = movie
    result = classify_stability(nuclei, membrane, predictions([(1, 2, 2, 0.9, 0.0, 0.0)]), PIXEL)
    frames = result.frames.set_index("T")
    # Nucleus 1 is a fragment in frame 1, so frames 2 and 3 (which test t-1 / t-2) lose that overlap.
    assert frames["stable_cells"].tolist() == [0, 0, 1]


def test_nuclei_outside_tissue_mask_are_not_classified(movie):
    nuclei, membrane = movie
    membrane = membrane.copy()
    membrane[:, 5:, 5:] = 0
    frame = classify_stability(nuclei, membrane, predictions(), PIXEL).frames.set_index("T").loc[3]
    assert (frame["unstable_cells"], frame["outside_membrane_cells"]) == (0, 1)


def test_intensity_gate_removes_outlying_stable_nuclei(movie):
    nuclei, membrane = movie
    intensity = np.full(nuclei.shape, 100.0)
    intensity[4][nuclei[4] == 1] = 1000.0
    result = classify_stability(nuclei, membrane, predictions(), PIXEL,
                                intensity_image=intensity, intensity_percentiles=(0, 75))
    assert result.frames.set_index("T").loc[4, "stable_gated_out"] == 1


def test_hourly_stability_uses_frame_means_and_window(movie):
    nuclei, membrane = movie
    frames = classify_stability(nuclei, membrane, predictions(), PIXEL).frames
    hourly = hourly_stability(frames, frames_per_hour=2, max_frames=4)
    assert hourly["hour_bin"].tolist() == [1]  # frames 2 and 3 only
    assert hourly.loc[0, f"unstable_{DENSITY}"] == pytest.approx(PER_CELL_DENSITY / 2)


def test_nucleus_membrane_ratio_counts_only_membrane_objects_with_a_nucleus():
    nuclei = np.zeros((1, 10, 10), dtype=np.uint16)
    nuclei[0, 1:3, 1:3] = 1
    nuclei[0, 1:3, 6:8] = 2
    membrane = np.zeros_like(nuclei)
    membrane[0, :5, :] = 1        # contains both nuclei
    membrane[0, 5:, :] = 2        # no nucleus: excluded from the ratio
    frame = nucleus_membrane_ratio(nuclei, membrane, predictions(), PIXEL).iloc[0]
    assert frame["nuclei_in_membrane"] == 2
    assert frame["membrane_objects"] == 1 and frame["membrane_objects_total"] == 2
    assert frame["nucleus_membrane_ratio"] == 2
    assert frame[f"membrane_objects_total_{DENSITY}"] == pytest.approx(2 * PER_CELL_DENSITY)

    fragment = predictions([(0, 1, 6, 0.9, 0.0, 0.0)])
    assert nucleus_membrane_ratio(nuclei, membrane, fragment, PIXEL).loc[0, "nucleus_membrane_ratio"] == 1


def test_tissue_growth_is_slope_of_mask_area():
    nuclei = np.zeros((4, 10, 10), dtype=np.uint16)
    nuclei[:, 0, 0] = 1
    membrane = np.zeros_like(nuclei)
    for t in range(4):
        membrane[t, 0, : t + 2] = 1   # mask grows by one pixel per frame
    frames = nucleus_membrane_ratio(nuclei, membrane, predictions(), PIXEL)
    hourly = hourly_ratio_and_growth(frames, frames_per_hour=4)
    expected = PIXEL ** 2 * 4  # 1 pixel per frame = 4 pixels per hour
    assert hourly.loc[0, "tissue_growth_per_h"] == pytest.approx(expected)
    mean_area = PIXEL ** 2 * np.mean([2, 3, 4, 5])
    assert hourly.loc[0, "tissue_growth_pct_per_h"] == pytest.approx(100 * expected / mean_area)


def test_read_stack_reads_only_requested_frames(tmp_path):
    labels = np.arange(5 * 8 * 8, dtype=np.uint16).reshape(5, 8, 8)
    path = tmp_path / "labels.tif"
    tiff.imwrite(path, labels, compression="zlib", photometric="minisblack")
    assert np.array_equal(read_stack(path, 3), labels[:3])
    assert np.array_equal(read_stack(path), labels)

    image = np.arange(5 * 2 * 8 * 8, dtype=np.uint16).reshape(5, 2, 8, 8)
    image_path = tmp_path / "image.tif"
    tiff.imwrite(image_path, image, imagej=True, metadata={"axes": "TCYX"})
    assert np.array_equal(read_stack(image_path, 2, channels=2), image[:2])
