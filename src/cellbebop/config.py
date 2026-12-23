"""Analysis settings: defaults, loading from a JSON file, and validation.

All parameters used in the paper live in one JSON file (``configs/paper_analysis.json``).
Every value that is not set in that file falls back to :data:`DEFAULT_SETTINGS`
below, so a config only needs to contain what differs from the defaults
(at minimum, the ``datasets`` section).

Relative paths in a config file are resolved against the folder that contains
the config file, not against the folder you run Python from.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

#: Figures produced by the track-based appearance/disappearance analysis
#: (:class:`cellbebop.plotting.FluctuationPlotter`); each can be switched off in ``plots``.
PLOT_NAMES = (
    "feature_scatter",
    "feature_histograms",
    "feature_overlays",
    "gated_counts",
    "normalized_gated_counts",
    "classified_by_dataset",
    "classified_by_condition",
    "normalized_classified_by_condition",
    "normalized_classified_by_dataset",
    "track_fragments",
    "appearance_disappearance_ratio",
)

#: Default settings. Values match the paper unless noted.
DEFAULT_SETTINGS: dict[str, Any] = {
    # Only the first `max_hours` of each recording are analysed (paper: 10 h).
    # null analyses the full recordings.
    "analysis_window": {"max_hours": None},
    # Column names in the TrackMate spot tables.
    "columns": {
        "track": "TRACK_ID",
        "frame": "FRAME",
        "x_um": "POSITION_X",
        "y_um": "POSITION_Y",
        "x_px": "POSITION_X_PX",
        "y_px": "POSITION_Y_PX",
        "area": "AREA",
        "intensity": "MEAN_INTENSITY_CH2",
    },
    # Column names in the division-CNN prediction tables.
    "inference_columns": {
        "t": "T",
        "y": "Y",
        "x": "X",
        "metaphase": "prob_metaphase",
        "daughter": "prob_daughter_cell",
        "fragment": "prob_cell_fragments",
    },
    # Track-based appearances/disappearances: track filtering and change ratios.
    "quantification": {
        "min_track_length": 5,
        "smoothing_window": 3,
        "ratio_lag_frames": 5,
    },
    # Track-based appearances/disappearances: candidate thresholds and CNN exclusions.
    "gating": {
        "area_appearance": 1.4,
        "area_disappearance": 0.75,
        "intensity_appearance": 1.3,
        "intensity_disappearance": 0.75,
        "division_probability": 0.9,
        "daughter_probability": 0.9,
        "fragment_probability": 0.8,
    },
    # Track-based appearances/disappearances: windows (frames) of the event filter.
    "classification": {
        "appearance_track_start_window": 10,
        "appearance_survival_window": 10,
        "fluctuation_window": 10,
        "disappearance_end_window": 10,
    },
    # Basal stability, object densities and tissue growth (notebook 03).
    "stability": {
        "window_frames": 2,
        "fragment_probability": 0.8,
        "division_probability": 0.8,
        "daughter_probability": 0.8,
        "use_intensity_gating": False,
        "intensity_percentiles": [5, 95],
        "area_per_density_um2": 10000,
    },
    "aggregation": {"frames_per_hour": 60},
    "conditions": {
        "order": ["CTRL", "MO"],
        "colors": {"CTRL": "#1f77b4", "MO": "#d62728"},
    },
    "outputs": {
        "directory": "outputs",
        "save_plots": True,
        "plot_formats": ["png"],
        "plot_dpi": 200,
        "save_tables": True,
        "save_plot_csvs": True,
        "save_colorized_tiffs": False,
        "save_one_hot_tiffs": False,
    },
    "plots": {name: True for name in PLOT_NAMES},
    "histograms": {
        "features": ["AREA", "MEAN_INTENSITY_CH2", "area_ratio", "intensity_ratio"],
        "limits": {
            "AREA": [0, 600],
            "MEAN_INTENSITY_CH2": [0, 3000],
            "area_ratio": [0, 3],
            "intensity_ratio": [0, 2],
        },
        "bins": 200,
    },
    # Comparison with manually annotated appearances/disappearances.
    "ground_truth": {
        "match_window_frames": 10,
        "frame_column": "axis-0",
        "y_column": "axis-1",
        "x_column": "axis-2",
    },
    # Manual true/false-positive review of detected events.
    "review": {
        "directory": "outputs/review",
        "export_directory": None,
        "sample_size": 50,
        "random_seed": 42,
        "max_frame": 480,
    },
}

#: Keys every dataset entry must have.
REQUIRED_DATASET_KEYS = (
    "condition",
    "tracks_csv",
    "segmentation",
    "inference_csv",
    "xy_pixel_size_um",
)


class ConfigError(ValueError):
    """Raised when the configuration is incomplete or inconsistent."""


@dataclass(frozen=True)
class DatasetSpec:
    """File paths and metadata of one recording (one explant).

    Attributes:
        name: Dataset name, e.g. ``"CTRL1-EXP1"`` (condition, replicate, experiment).
        condition: Experimental condition, e.g. ``"CTRL"`` or ``"MO"`` (Has1 morpholino).
        tracks_csv: TrackMate spot table of the tracked nuclei.
        segmentation: Nucleus label stack (T, Y, X); each nucleus has its own integer label.
        inference_csv: Division-CNN class probabilities for every segmented nucleus.
        xy_pixel_size_um: Pixel size in micrometres.
        membrane_segmentation: Membrane label stack (T, Y, X), if configured.
        image: Two-channel max-projection movie (T, C, Y, X), if configured.
        appearance_gt_csv: Manually annotated appearances (napari points), if any.
        disappearance_gt_csv: Manually annotated disappearances (napari points), if any.
    """

    name: str
    condition: str
    tracks_csv: Path
    segmentation: Path
    inference_csv: Path
    xy_pixel_size_um: float
    membrane_segmentation: Path | None = None
    image: Path | None = None
    appearance_gt_csv: Path | None = None
    disappearance_gt_csv: Path | None = None

    @property
    def has_ground_truth(self) -> bool:
        """True when both ground-truth annotation files are configured."""
        return self.appearance_gt_csv is not None and self.disappearance_gt_csv is not None


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` in which nested values are replaced by those in ``override``."""
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class AnalysisConfig:
    """Validated analysis settings.

    Create it from a file with :meth:`from_file`. Sections are read like a
    dictionary (``config["gating"]["fragment_probability"]``); datasets are
    available as :class:`DatasetSpec` objects through :attr:`datasets`.

    Example:
        >>> config = AnalysisConfig.from_file("configs/paper_analysis.json")
        >>> config.datasets["CTRL1-EXP1"].segmentation
        >>> config.max_frames   # 600 for 10 h at 60 frames per hour
    """

    def __init__(self, data: Mapping[str, Any], base_dir: str | Path = "."):
        """Merge ``data`` over the defaults and validate the result.

        Args:
            data: Settings, as parsed from JSON.
            base_dir: Folder against which relative paths are resolved.
        """
        self.base_dir = Path(base_dir).resolve()
        self.data = deep_merge(DEFAULT_SETTINGS, data)
        self._validate()

    @classmethod
    def from_file(cls, path: str | Path) -> "AnalysisConfig":
        """Load a JSON config file; relative paths in it resolve against its folder."""
        path = Path(path).resolve()
        with path.open("r", encoding="utf-8") as handle:
            return cls(json.load(handle), base_dir=path.parent)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def resolve(self, value: str | Path) -> Path:
        """Turn a path from the config into an absolute path."""
        path = Path(value)
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    def _optional_path(self, entry: Mapping[str, Any], key: str) -> Path | None:
        return self.resolve(entry[key]) if entry.get(key) else None

    @property
    def datasets(self) -> dict[str, DatasetSpec]:
        """All configured recordings, keyed by dataset name."""
        specs = {}
        for name, entry in self.data["datasets"].items():
            gt = entry.get("ground_truth") or {}
            specs[name] = DatasetSpec(
                name=name,
                condition=entry["condition"],
                tracks_csv=self.resolve(entry["tracks_csv"]),
                segmentation=self.resolve(entry["segmentation"]),
                inference_csv=self.resolve(entry["inference_csv"]),
                xy_pixel_size_um=float(entry["xy_pixel_size_um"]),
                membrane_segmentation=self._optional_path(entry, "membrane_segmentation"),
                image=self._optional_path(entry, "image"),
                appearance_gt_csv=self._optional_path(gt, "appearance_csv"),
                disappearance_gt_csv=self._optional_path(gt, "disappearance_csv"),
            )
        return specs

    @property
    def conditions(self) -> list[str]:
        """Condition names in plotting order."""
        return list(self.data["conditions"]["order"])

    @property
    def condition_colors(self) -> dict[str, str]:
        """Plot colour of each condition."""
        return dict(self.data["conditions"]["colors"])

    @property
    def frames_per_hour(self) -> int:
        """Number of frames in one hour (60 for 1-minute frame intervals)."""
        return int(self.data["aggregation"]["frames_per_hour"])

    @property
    def max_hours(self) -> float | None:
        """Length of the analysed time window in hours, or ``None`` for full recordings."""
        value = self.data["analysis_window"]["max_hours"]
        return None if value is None else float(value)

    @property
    def max_frames(self) -> int | None:
        """Number of analysed frames from the start of each recording, or ``None``.

        Results are reported for frames ``0 .. max_frames - 1``. A few frames after
        the window may still be read where a method looks ahead in time (for
        example, the stability test at t+1 and t+2).
        """
        hours = self.max_hours
        return None if hours is None else int(round(hours * self.frames_per_hour))

    @property
    def output_dir(self) -> Path:
        """Folder where plots and tables are written."""
        return self.resolve(self.data["outputs"]["directory"])

    @property
    def review_dir(self) -> Path:
        """Folder with the manual-review sample tables and painted label files."""
        return self.resolve(self.data["review"]["directory"])

    def restricted_to(self, names: Iterable[str]) -> "AnalysisConfig":
        """Return a copy that contains only the named datasets."""
        names = list(names)
        unknown = [name for name in names if name not in self.data["datasets"]]
        if unknown:
            raise ConfigError(f"Unknown datasets: {unknown}")
        data = copy.deepcopy(self.data)
        data["datasets"] = {name: data["datasets"][name] for name in names}
        return AnalysisConfig(data, self.base_dir)

    def _validate(self) -> None:
        datasets = self.data.get("datasets")
        if not datasets:
            raise ConfigError("Config must define at least one dataset under 'datasets'.")
        conditions = self.data["conditions"]["order"]
        for name, entry in datasets.items():
            missing = [key for key in REQUIRED_DATASET_KEYS if key not in entry]
            if missing:
                raise ConfigError(f"Dataset '{name}' is missing keys: {missing}")
            if entry["condition"] not in conditions:
                raise ConfigError(
                    f"Dataset '{name}' has condition '{entry['condition']}' "
                    f"which is not in conditions.order {conditions}"
                )
            if float(entry["xy_pixel_size_um"]) <= 0:
                raise ConfigError(f"Dataset '{name}': xy_pixel_size_um must be positive.")
        if self.data["aggregation"]["frames_per_hour"] <= 0:
            raise ConfigError("aggregation.frames_per_hour must be positive.")
        max_hours = self.data["analysis_window"]["max_hours"]
        if max_hours is not None and float(max_hours) <= 0:
            raise ConfigError("analysis_window.max_hours must be positive or null.")
        if self.data["quantification"]["ratio_lag_frames"] < 1:
            raise ConfigError("quantification.ratio_lag_frames must be at least 1.")
        if int(self.data["stability"]["window_frames"]) < 1:
            raise ConfigError("stability.window_frames must be at least 1.")
        unknown_plots = set(self.data["plots"]) - set(PLOT_NAMES)
        if unknown_plots:
            raise ConfigError(f"Unknown plot toggles: {sorted(unknown_plots)}")
