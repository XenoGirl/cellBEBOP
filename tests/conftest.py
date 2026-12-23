"""Synthetic two-dataset fixture with one clean appearance and one clean disappearance."""
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import pytest
import tifffile as tiff

FRAMES = 60
PIXEL_SIZE = 0.5
APPEARANCE_TRACK = 1   # area/intensity jump at frame 8
DISAPPEARANCE_TRACK = 2  # area/intensity drop at frame 45, track ends at 49


def _segmentation():
    seg = np.zeros((FRAMES, 30, 30), dtype=np.uint16)
    seg[:, 6:11, 6:11] = APPEARANCE_TRACK
    seg[:50, 18:23, 18:23] = DISAPPEARANCE_TRACK
    return seg


def _tracks():
    descriptors = pd.DataFrame(
        [["Label", "Spot ID", 0, 0, 0, 0, 0, 0]] * 3,
        columns=["LABEL", "ID", "TRACK_ID", "FRAME", "POSITION_X", "POSITION_Y", "AREA", "MEAN_INTENSITY_CH2"],
    )
    rows = []
    for frame in range(FRAMES):
        step = 40.0 if frame < 8 else 100.0
        rows.append(["a", len(rows), APPEARANCE_TRACK, frame, 8 * PIXEL_SIZE, 8 * PIXEL_SIZE, step, step * 10])
    for frame in range(50):
        level = 100.0 if frame < 45 else 40.0
        rows.append(["b", len(rows), DISAPPEARANCE_TRACK, frame, 20 * PIXEL_SIZE, 20 * PIXEL_SIZE, level, level * 10])
    data = pd.DataFrame(rows, columns=descriptors.columns)
    return pd.concat([descriptors, data], ignore_index=True)


@pytest.fixture()
def synthetic_config(tmp_path):
    seg_path = tmp_path / "labels.tif"
    tiff.imwrite(seg_path, _segmentation())
    tracks_path = tmp_path / "spots.csv"
    _tracks().to_csv(tracks_path, index=False)
    inference_path = tmp_path / "inference.csv"
    pd.DataFrame(
        {"T": [0], "Y": [0], "X": [0], "prob_metaphase": [0.0], "prob_daughter_cell": [0.0], "prob_cell_fragments": [0.0]}
    ).to_csv(inference_path, index=False)

    appearance_gt = tmp_path / "gt_appearance.csv"
    pd.DataFrame({"axis-0": [9], "axis-1": [8], "axis-2": [8]}).to_csv(appearance_gt, index=False)
    disappearance_gt = tmp_path / "gt_disappearance.csv"
    pd.DataFrame({"axis-0": [47, 10], "axis-1": [20, 8], "axis-2": [20, 8]}).to_csv(disappearance_gt, index=False)

    def entry(condition, with_gt=False):
        data = {
            "condition": condition,
            "tracks_csv": str(tracks_path),
            "segmentation": str(seg_path),
            "inference_csv": str(inference_path),
            "xy_pixel_size_um": PIXEL_SIZE,
        }
        if with_gt:
            data["ground_truth"] = {
                "appearance_csv": str(appearance_gt),
                "disappearance_csv": str(disappearance_gt),
            }
        return data

    return {
        "datasets": {"CTRL-A": entry("CTRL", with_gt=True), "MO-A": entry("MO")},
        "outputs": {"directory": str(tmp_path / "out")},
        "review": {"directory": str(tmp_path / "review"), "sample_size": 5, "random_seed": 1, "max_frame": None},
    }
