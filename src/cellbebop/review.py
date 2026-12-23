"""Manual review of detected appearances/disappearances (false positive rate).

Up to 50 successful events per dataset and event type are drawn at random
(within the first ``max_frame`` frames) and saved as a table. In napari, the
reviewer paints each sampled position with label 1 (true positive, a real
appearance/disappearance) or 2 (false positive). :meth:`ManualReview.export_labels`
reads the painted values back at the sampled positions, and
:meth:`ManualReview.summarize_exports` counts true and false positives.

The published review tables (``*_review.csv``) and painted label files
(``*_review_labels.tif``) can be loaded with :meth:`ManualReview.load_manifests`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import tifffile as tiff

from .quantification import LABEL_COL

logger = logging.getLogger(__name__)

REVIEW_EVENT_CLASSES = {
    "appearance": "successful appearance",
    "disappearance": "successful disappearance",
}
REVIEW_LABEL_VALUES = {1: "TP", 2: "FP"}
SUMMARY_COLUMNS = [
    "Dataset", "event_type", "true_positives", "false_positives", "reviewed",
    "unreviewed", "tp_fraction_of_reviewed", "fp_fraction_of_reviewed",
]


class ManualReview:
    """Draws a reproducible random sample of events and records TP/FP decisions painted in napari."""

    def __init__(self, config):
        """Read review settings from the config.

        Args:
            config: `AnalysisConfig`.
        """
        settings = config["review"]
        self.config = config
        self.sample_size = int(settings["sample_size"])
        self.seed = int(settings["random_seed"])
        self.max_frame = settings["max_frame"]
        self.directory = config.review_dir
        export = settings.get("export_directory")
        self.export_directory = config.resolve(export) if export else self.directory / "napari_exports"
        self.track_col = config["columns"]["track"]
        self.frame_col = config["columns"]["frame"]
        self.x_col = config["columns"]["x_px"]
        self.y_col = config["columns"]["y_px"]
        self.samples: dict[tuple[str, str], pd.DataFrame] = {}

    def sample(self, results, datasets: list[str] | None = None) -> dict[tuple[str, str], pd.DataFrame]:
        """Sample up to `sample_size` successful events per dataset and event type.

        Args:
            results: `AnalysisResults` from the pipeline.
            datasets: Optional subset of dataset names.

        Returns:
            Review tables keyed by (dataset, event_type).
        """
        for name, result in results.datasets.items():
            if datasets is not None and name not in datasets:
                continue
            table = result.classified
            if self.max_frame is not None:
                table = table[table[self.frame_col] < self.max_frame]
            for event_type, event_class in REVIEW_EVENT_CLASSES.items():
                self.samples[(name, event_type)] = self._sample_one(
                    name, result.condition, event_type, event_class, table
                )
        return self.samples

    def _sample_one(self, dataset, condition, event_type, event_class, table) -> pd.DataFrame:
        candidates = table.loc[table["event_class"] == event_class].drop_duplicates(
            subset=[self.track_col, self.frame_col, "event_class"]
        )
        candidates = candidates.dropna(
            subset=[self.track_col, self.frame_col, self.x_col, self.y_col, LABEL_COL]
        )
        count = min(self.sample_size, len(candidates))
        sampled = candidates.sample(n=count, random_state=self.seed).reset_index(drop=True)

        sampled["sample_id"] = [f"{dataset}_{event_type}_{i + 1:03d}" for i in range(len(sampled))]
        sampled["Dataset"] = dataset
        sampled["Condition"] = condition
        sampled["event_type"] = event_type
        sampled["event_class"] = event_class
        sampled["T"] = sampled[self.frame_col].astype(int)
        sampled["Y"] = sampled[self.y_col].astype(float)
        sampled["X"] = sampled[self.x_col].astype(float)
        sampled["manual_label"] = ""
        sampled["review_notes"] = ""
        logger.info("%s %s: sampled %d of %d candidates", dataset, event_type, count, len(candidates))
        return sampled[[
            "sample_id", "Dataset", "Condition", "event_type", "event_class",
            self.track_col, self.frame_col, LABEL_COL, "T", "Y", "X",
            "manual_label", "review_notes",
        ]]

    def manifest_path(self, dataset: str, event_type: str) -> Path:
        """Path of the canonical manifest CSV for a dataset and event type."""
        return self.directory / f"{dataset}_{event_type}_review.csv"

    def save_manifests(self) -> list[Path]:
        """Write one manifest CSV per dataset and event type without overwriting.

        If the manifest already exists, a numeric suffix is added (`_review_2.csv`, `_review_3.csv`, ...).

        Returns:
            Paths of the written manifests.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for (dataset, event_type), sample in self.samples.items():
            path = self.manifest_path(dataset, event_type)
            counter = 2
            while path.exists():
                path = self.directory / f"{dataset}_{event_type}_review_{counter}.csv"
                counter += 1
            sample.to_csv(path, index=False)
            paths.append(path)
        return paths

    def load_manifests(self, datasets: list[str] | None = None) -> dict[tuple[str, str], pd.DataFrame]:
        """Load previously saved manifests (`<dataset>_<event_type>_review.csv`) as the active samples.

        Args:
            datasets: Optional subset of dataset names; defaults to all configured datasets.

        Returns:
            Review tables keyed by (dataset, event_type); missing files are skipped with a warning.
        """
        self.samples = {}
        for name in datasets or list(self.config.datasets):
            for event_type in REVIEW_EVENT_CLASSES:
                path = self.manifest_path(name, event_type)
                if not path.is_file():
                    logger.warning("No manifest found: %s", path)
                    continue
                sample = pd.read_csv(path)
                for column in ("manual_label", "review_notes"):
                    sample[column] = sample[column].fillna("") if column in sample else ""
                self.samples[(name, event_type)] = sample
        return self.samples

    def label_path(self, dataset: str, event_type: str) -> Path:
        """Path where the painted napari Labels layer should be saved.

        Args:
            dataset: Dataset name.
            event_type: `appearance` or `disappearance`.

        Returns:
            TIFF path.
        """
        return self.directory / f"{dataset}_{event_type}_review_labels.tif"

    def open_viewer(self, dataset: str, event_type: str, segmentation: np.ndarray, run: bool = True):
        """Open napari with sample points; paint label 1 for TP and 2 for FP.

        Args:
            dataset: Dataset name.
            event_type: `appearance` or `disappearance`.
            segmentation: TYX label stack of the dataset.
            run: Call `napari.run()` after opening.

        Returns:
            The napari viewer.
        """
        import napari

        sample = self._get_sample(dataset, event_type)
        viewer = napari.Viewer(title=f"Review {event_type}: {dataset}")
        viewer.add_labels(segmentation, name=f"{dataset} nucleus labels", opacity=0.30)
        review_layer = viewer.add_labels(
            np.zeros(segmentation.shape, dtype=np.uint8),
            name=f"{dataset} {event_type} TP-FP review",
            opacity=0.65,
            colormap={1: "cyan", 2: "magenta", None: "transparent"},
        )
        viewer.add_points(
            sample[["T", "Y", "X"]].to_numpy(dtype=float),
            name=f"{dataset} {event_type} samples",
            ndim=3,
            size=20,
        )
        print("Paint label 1 (cyan) for TP; paint label 2 (magenta) for FP.")
        print(f"Save the painted Labels layer to: {self.label_path(dataset, event_type)}")
        viewer.layers.selection.active = review_layer
        review_layer.mode = "paint"
        review_layer.selected_label = 1
        if run:
            napari.run()
        return viewer

    def export_labels(
        self,
        label_tiff_path: str | Path,
        dataset: str,
        event_type: str,
        segmentation_shape: tuple[int, int, int],
    ) -> pd.DataFrame:
        """Map painted TP/FP values to the sampled points and save the result.

        Args:
            label_tiff_path: TIFF saved from the napari review Labels layer.
            dataset: Dataset name.
            event_type: `appearance` or `disappearance`.
            segmentation_shape: TYX shape the TIFF must match.

        Returns:
            The sampled points with `manual_label` / `review_result` filled in.
        """
        sample = self._get_sample(dataset, event_type).reset_index(drop=True)
        mask = np.squeeze(tiff.imread(label_tiff_path)).astype(np.uint8)
        if mask.shape != tuple(segmentation_shape):
            raise ValueError(
                f"Review TIFF shape {mask.shape} does not match the dataset TYX shape "
                f"{tuple(segmentation_shape)}. Save the Labels layer with its full TYX dimensions."
            )

        rows = sample.rename(columns={"event_class": "automated_event_class"})
        coords = sample[["T", "Y", "X"]].to_numpy(dtype=float)
        t, y, x = (np.rint(coords[:, i]).astype(int) for i in range(3))
        in_bounds = (
            (t >= 0) & (t < mask.shape[0]) & (y >= 0) & (y < mask.shape[1]) & (x >= 0) & (x < mask.shape[2])
        )
        values = np.zeros(len(rows), dtype=np.uint8)
        values[in_bounds] = mask[t[in_bounds], y[in_bounds], x[in_bounds]]
        labels = pd.Series(values).map(REVIEW_LABEL_VALUES).fillna("")
        rows["review_label_value"] = values
        rows["manual_label"] = labels
        rows["review_result"] = labels

        self.export_directory.mkdir(parents=True, exist_ok=True)
        mask_path = self.export_directory / f"{dataset}_{event_type}_review_labels.tif"
        points_path = self.export_directory / f"{dataset}_{event_type}_reviewed_points.csv"
        tiff.imwrite(mask_path, mask, imagej=True, metadata={"axes": "TYX"})
        rows.to_csv(points_path, index=False)
        logger.info("Saved %s and %s", mask_path, points_path)
        return rows

    def summarize_exports(self, export_directory: str | Path | None = None) -> pd.DataFrame:
        """Count painted TP/FP samples per dataset and event type; unpainted samples are ignored.

        Args:
            export_directory: Folder with `*_reviewed_points.csv`; defaults to the napari export folder.

        Returns:
            Summary table with counts and fractions.
        """
        directory = Path(export_directory) if export_directory else self.export_directory
        rows = []
        for path in sorted(directory.glob("*_reviewed_points.csv")):
            reviewed = pd.read_csv(path)
            if "manual_label" not in reviewed.columns or reviewed.empty:
                continue
            labels = reviewed["manual_label"].fillna("").astype(str).str.strip().str.upper()
            tp, fp = int((labels == "TP").sum()), int((labels == "FP").sum())
            done = tp + fp
            rows.append({
                "Dataset": reviewed["Dataset"].iloc[0],
                "event_type": reviewed["event_type"].iloc[0],
                "true_positives": tp,
                "false_positives": fp,
                "reviewed": done,
                "unreviewed": len(reviewed) - done,
                "tp_fraction_of_reviewed": tp / done if done else np.nan,
                "fp_fraction_of_reviewed": fp / done if done else np.nan,
            })
        return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)

    def _get_sample(self, dataset: str, event_type: str) -> pd.DataFrame:
        key = (dataset, event_type)
        if key not in self.samples:
            raise KeyError(f"No review sample exists for {dataset} / {event_type}; call sample() first.")
        return self.samples[key]
