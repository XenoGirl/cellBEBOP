"""Track-based appearances and disappearances: the whole analysis for all recordings.

:class:`FluctuationPipeline` runs, for every dataset in the config,

1. :class:`~cellbebop.quantification.TrackQuantifier`: area and intensity change ratios per track;
2. :class:`~cellbebop.gating.EventGate`: candidate appearances/disappearances, excluding
   divisions, daughter cells and fragments predicted by the division CNN;
3. :class:`~cellbebop.classification.TrackEventClassifier`: successful, unsuccessful or
   fluctuating events;
4. :class:`~cellbebop.aggregation.HourlyAggregator`: hourly counts and rates within the
   analysis window.

It can also compare the detected events with manual annotations
(:meth:`FluctuationPipeline.evaluate_ground_truth`).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .aggregation import HourlyAggregator
from .classification import TrackEventClassifier
from .config import AnalysisConfig, DatasetSpec
from .gating import EventGate
from .ground_truth import GroundTruthEvaluator, GroundTruthResult
from .io import DatasetLoader
from .progress import report
from .quantification import TrackQuantifier
from .visualization import StackExporter

logger = logging.getLogger(__name__)


@dataclass
class DatasetResult:
    """Results of one dataset.

    Attributes:
        classified: One row per tracked nucleus and frame, with change ratios, candidate
            flags and the event class (if any).
        events: One row per classified event (track, frame, event type and class),
            over the whole recording.
        gated_hourly, classified_hourly, fragments_hourly: Hourly tables within the
            analysis window.
    """

    name: str
    condition: str
    classified: pd.DataFrame
    events: pd.DataFrame
    gated_hourly: pd.DataFrame
    classified_hourly: pd.DataFrame
    fragments_hourly: pd.DataFrame


class AnalysisResults:
    """Results of all datasets.

    Attributes:
        datasets: :class:`DatasetResult` per dataset name.
        gated_hourly: Candidate appearances/disappearances per hour and dataset.
        classified_hourly: Classified events per hour and dataset, raw and divided by
            the mean number of non-fragment nuclei (``succ_app_norm``, ``succ_disapp_norm``).
        fragments_hourly: Number of short tracks (< 5 and < 10 frames) per hour of track start.
        ratio_table: Successful appearances / successful disappearances per dataset and hour.
    """

    def __init__(self, config: AnalysisConfig, datasets: dict[str, DatasetResult]):
        """Concatenate the per-dataset hourly tables.

        Args:
            config: Analysis configuration.
            datasets: Results keyed by dataset name.
        """
        self.config = config
        self.datasets = datasets
        self.gated_hourly = self._concat("gated_hourly")
        self.classified_hourly = self._concat("classified_hourly")
        self.fragments_hourly = self._concat("fragments_hourly")
        self.ratio_table = (
            HourlyAggregator.appearance_disappearance_ratio(self.classified_hourly)
            if not self.classified_hourly.empty
            else pd.DataFrame()
        )

    def _concat(self, attribute: str) -> pd.DataFrame:
        frames = [getattr(result, attribute) for result in self.datasets.values()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def feature_table(self, columns: list[str]) -> pd.DataFrame:
        """Concatenate selected per-observation columns across datasets.

        Args:
            columns: Column names to keep (`Dataset` and `Condition` are always included).

        Returns:
            Combined table.
        """
        keep = ["Dataset", "Condition", *columns]
        return pd.concat([r.classified[keep] for r in self.datasets.values()], ignore_index=True)

    def event_summary(self) -> pd.DataFrame:
        """Event clusters of all datasets with dataset and condition columns."""
        frames = [r.events.assign(Dataset=r.name, Condition=r.condition) for r in self.datasets.values()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def save_tables(self, directory: str | Path) -> list[Path]:
        """Write the summary tables as CSV files.

        Args:
            directory: Output folder.

        Returns:
            Written paths.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tables = {
            "gated_hourly_counts": self.gated_hourly,
            "classified_hourly_counts": self.classified_hourly,
            "track_fragments_hourly": self.fragments_hourly,
            "appearance_disappearance_ratio": self.ratio_table,
            "classified_events": self.event_summary(),
        }
        paths = []
        for name, table in tables.items():
            path = directory / f"{name}.csv"
            table.to_csv(path, index=False)
            paths.append(path)
            logger.info("Saved %s", path)
        return paths


class FluctuationPipeline:
    """Runs the track-based appearance/disappearance analysis for all configured recordings.

    Example:
        >>> config = AnalysisConfig.from_file("configs/paper_analysis.json")
        >>> results = FluctuationPipeline(config).run()
        >>> results.classified_hourly     # hourly event counts and rates per dataset
    """

    def __init__(self, config: AnalysisConfig, show_progress: bool = True):
        """Build the pipeline stages from the config.

        Args:
            config: Analysis configuration.
            show_progress: Report each recording and show progress bars over its tracks.
        """
        self.config = config
        self.show_progress = show_progress
        self.loader = DatasetLoader(config, verbose=show_progress)
        columns = config["columns"]
        quant = config["quantification"]
        self.quantifier = TrackQuantifier(
            columns,
            min_track_length=quant["min_track_length"],
            smoothing_window=quant["smoothing_window"],
            ratio_lag_frames=quant["ratio_lag_frames"],
            show_progress=show_progress,
        )
        self.gate = EventGate(columns, config["inference_columns"], config["gating"])
        self.classifier = TrackEventClassifier(columns, config["classification"], show_progress)
        self.aggregator = HourlyAggregator(columns, config.frames_per_hour, config.max_hours)
        self.exporter = StackExporter(columns["frame"])

    def run(
        self,
        save_colorized_tiffs: bool | None = None,
        save_one_hot_tiffs: bool | None = None,
    ) -> AnalysisResults:
        """Process every configured dataset.

        Args:
            save_colorized_tiffs: Override `outputs.save_colorized_tiffs`.
            save_one_hot_tiffs: Override `outputs.save_one_hot_tiffs`.

        Returns:
            `AnalysisResults` for all datasets.
        """
        outputs = self.config["outputs"]
        colorized = outputs["save_colorized_tiffs"] if save_colorized_tiffs is None else save_colorized_tiffs
        one_hot = outputs["save_one_hot_tiffs"] if save_one_hot_tiffs is None else save_one_hot_tiffs

        datasets = {}
        for number, spec in enumerate(self.config.datasets.values(), start=1):
            report(f"[{number}/{len(self.config.datasets)}] {spec.name} ({spec.condition})", self.show_progress)
            datasets[spec.name] = self._process(spec, colorized, one_hot)
        return AnalysisResults(self.config, datasets)

    def _process(self, spec: DatasetSpec, colorized: bool, one_hot: bool) -> DatasetResult:
        prepared = self.quantifier.prepare(self.loader.tracks(spec), spec.xy_pixel_size_um)
        fragments = self.aggregator.fragment_counts(prepared, spec.name, spec.condition)

        segmentation = self.loader.segmentation(spec)
        quant = self.quantifier.quantify(prepared, segmentation, spec.name, spec.condition)
        if quant.empty:
            raise ValueError(f"{spec.name}: no usable tracks after quantification.")

        gated = self.gate.gate(quant, segmentation, self.loader.inference(spec))
        classified, events = self.classifier.classify(gated)
        logger.info("%s: %d event clusters classified", spec.name, len(events))

        if colorized or one_hot:
            self.exporter.save(
                self.config.output_dir / "tiffs", spec.name, segmentation, classified, colorized, one_hot
            )

        return DatasetResult(
            name=spec.name,
            condition=spec.condition,
            classified=classified,
            events=events,
            gated_hourly=self.aggregator.gated_counts(gated, spec.name, spec.condition),
            classified_hourly=self.aggregator.classified_counts(classified, events, spec.name, spec.condition),
            fragments_hourly=fragments,
        )

    def segmentation(self, dataset: str) -> np.ndarray:
        """Load the label stack of a dataset on demand.

        Args:
            dataset: Dataset name.

        Returns:
            TYX label stack.
        """
        return self.loader.segmentation(self.config.datasets[dataset])

    def metric_stacks(self, results: AnalysisResults, dataset: str) -> dict[str, np.ndarray]:
        """Build the colorized ratio stacks for one dataset (for napari or export)."""
        return self.exporter.metric_stacks(self.segmentation(dataset), results.datasets[dataset].classified)

    def event_stacks(self, results: AnalysisResults, dataset: str) -> dict[str, np.ndarray]:
        """Build the one-hot event stacks for one dataset (for napari or export)."""
        return self.exporter.event_stacks(self.segmentation(dataset), results.datasets[dataset].classified)

    def load_ground_truth(self) -> dict[str, dict[str, pd.DataFrame]]:
        """Read the configured ground-truth annotation tables.

        Returns:
            Annotation tables keyed by dataset, then `appearance` / `disappearance`.
        """
        return {
            spec.name: {
                "appearance": self.loader.annotations(spec.appearance_gt_csv),
                "disappearance": self.loader.annotations(spec.disappearance_gt_csv),
            }
            for spec in self.config.datasets.values()
            if spec.has_ground_truth
        }

    def evaluate_ground_truth(
        self,
        results: AnalysisResults,
        annotations: dict[str, dict[str, pd.DataFrame]] | None = None,
    ) -> GroundTruthResult:
        """Score automated successful events against ground-truth annotations.

        Args:
            results: Output of `run`.
            annotations: Output of `load_ground_truth`; loaded from the config if omitted.

        Returns:
            Per-dataset, per-condition, and per-annotation tables.
        """
        columns = self.config["columns"]
        evaluator = GroundTruthEvaluator(columns["track"], columns["frame"], self.config["ground_truth"])
        annotations = annotations if annotations is not None else self.load_ground_truth()
        summary_rows, match_rows = [], []
        for spec in self.config.datasets.values():
            if spec.name not in annotations:
                continue
            report(f"{spec.name}: comparing with manual annotations", self.show_progress)
            result = results.datasets[spec.name]
            rows, matches = evaluator.evaluate_dataset(
                spec.name, spec.condition, self.segmentation(spec.name),
                result.classified, result.events, annotations[spec.name],
            )
            summary_rows += rows
            match_rows += matches

        per_dataset = pd.DataFrame(summary_rows)
        per_condition = evaluator.pool_by_condition(per_dataset) if not per_dataset.empty else pd.DataFrame()
        return GroundTruthResult(per_dataset, per_condition, pd.DataFrame(match_rows))
