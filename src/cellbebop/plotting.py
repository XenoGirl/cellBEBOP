"""Plots: condition time courses and the figures of the track-based appearance analysis.

All time courses show, per condition, the mean across datasets in each 1 h bin
(line) and ± 1 SD across datasets (shaded band). Hour 0 is the first hour of
imaging (frames 0-59).
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .aggregation import TARGET_CLASSES, condition_summary
from .config import AnalysisConfig, PLOT_NAMES
from .quantification import AREA_RATIO_COL, INTENSITY_RATIO_COL

logger = logging.getLogger(__name__)

def plot_condition_timecourse(
    summary: pd.DataFrame,
    column: str,
    conditions,
    colors: dict[str, str],
    ax=None,
    title: str | None = None,
    ylabel: str | None = None,
    reference: float | None = None,
    clip_lower: bool = False,
):
    """Draw the hourly mean ± SD of one quantity for each condition.

    Args:
        summary: Output of :func:`cellbebop.aggregation.condition_summary`, with
            ``<column>_mean`` and ``<column>_std`` per ``Condition`` and ``hour_bin``.
        column: Quantity to draw.
        conditions: Conditions in drawing order.
        colors: Colour per condition.
        ax: Matplotlib axes; a new figure is created if ``None``.
        title, ylabel: Axis title and y-axis label.
        reference: Draw a dotted horizontal line at this value (e.g. ratio 1).
        clip_lower: Do not draw the SD band below 0.

    Returns:
        The axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    for condition in conditions:
        sub = summary[summary["Condition"] == condition].sort_values("hour_bin")
        if sub.empty:
            continue
        color = colors.get(condition, "black")
        mean, std = sub[f"{column}_mean"], sub[f"{column}_std"].fillna(0)
        lower = (mean - std).clip(lower=0) if clip_lower else mean - std
        ax.plot(sub["hour_bin"], mean, color=color, marker="o", linewidth=2, label=condition)
        ax.fill_between(sub["hour_bin"].to_numpy(), lower.to_numpy(), (mean + std).to_numpy(),
                        color=color, alpha=0.2, linewidth=0)
    if reference is not None:
        ax.axhline(reference, color="grey", linestyle=":", linewidth=1)
    if title:
        ax.set_title(title)
    ax.set_xlabel("Time (hours)")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Condition")
    return ax


def save_figure(fig, directory: str | Path, name: str, formats=("png",), dpi: int = 300) -> list[Path]:
    """Save a figure as ``<directory>/<name>.<format>`` for each format."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = directory / f"{name}.{extension}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    return paths


CLASS_LABELS = {
    "successful appearance": "Successful appearances",
    "successful disappearance": "Successful disappearances",
    "fluctuating": "Fluctuating events",
}


class FluctuationPlotter:
    """Creates, optionally saves, and optionally shows each analysis figure.

    Every plot method accepts `plot_filename` (base name or name with extension, default the
    method name), `save_csv` (write the plotted data), and `csv_save_path` (CSV file or folder;
    defaults to `output_dir`).

    Labels can be overridden per call: `title` (figure title; the axis title for single-panel
    plots), `subplot_titles`, `xlabel`, and `ylabel`. The last three take a string (applied to
    all panels) or a list with one entry per panel in drawing order; `None` entries keep the default.
    """

    def __init__(self, config: AnalysisConfig, output_dir: str | Path | None = None, show: bool = False):
        """Store plotting settings.

        Args:
            config: Analysis configuration.
            output_dir: Folder for saved figures; `None` disables saving.
            show: Call `plt.show()` for each figure (use in notebooks).
        """
        outputs = config["outputs"]
        self.config = config
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.show = show
        self.formats = outputs["plot_formats"]
        self.dpi = outputs["plot_dpi"]
        self.conditions = config.conditions
        self.colors = config.condition_colors
        self.lag = config["quantification"]["ratio_lag_frames"]

    def render_all(self, results) -> dict[str, plt.Figure]:
        """Render every plot enabled in the config.

        Args:
            results: `AnalysisResults`.

        Returns:
            Figures keyed by plot name.
        """
        save_csv = self.output_dir is not None and self.config["outputs"]["save_plot_csvs"]
        figures = {}
        for name in PLOT_NAMES:
            if self.config["plots"].get(name, True):
                figures[name] = getattr(self, name)(results, save_csv=save_csv)
        return figures

    def _csv_path(self, stem: str, csv_save_path: str | Path | None) -> Path:
        if csv_save_path is not None:
            path = Path(csv_save_path)
            return path if path.suffix.lower() == ".csv" else path / f"{stem}.csv"
        if self.output_dir is not None:
            return self.output_dir / f"{stem}.csv"
        raise ValueError("save_csv requires csv_save_path or a plotter output_dir.")

    @staticmethod
    def _per_axis(value, count: int) -> list:
        if value is None:
            return [None] * count
        if isinstance(value, str):
            return [value] * count
        values = list(value)
        return values[:count] + [None] * (count - len(values))

    def _apply_labels(self, fig, title, subplot_titles, xlabel, ylabel, default_title) -> None:
        axes = fig.axes
        if title is not None and len(axes) == 1:
            axes[0].set_title(title, fontsize=13, fontweight="bold")
        elif title is not None:
            fig.suptitle(title, fontsize=15)
        elif default_title:
            fig.suptitle(default_title, fontsize=15)
        for ax, text in zip(axes, self._per_axis(subplot_titles, len(axes))):
            if text is not None:
                ax.set_title(text, fontsize=13, fontweight="bold")
        for ax, text in zip(axes, self._per_axis(xlabel, len(axes))):
            if text is not None:
                ax.set_xlabel(text, fontsize=11)
        for ax, text in zip(axes, self._per_axis(ylabel, len(axes))):
            if text is not None:
                ax.set_ylabel(text, fontsize=11)

    def _finish(
        self,
        fig: plt.Figure,
        name: str,
        default_title: str | None = None,
        *,
        data: pd.DataFrame | None = None,
        plot_filename: str | None = None,
        save_csv: bool = False,
        csv_save_path: str | Path | None = None,
        title: str | None = None,
        subplot_titles=None,
        xlabel=None,
        ylabel=None,
    ) -> plt.Figure:
        filename = Path(plot_filename) if plot_filename else Path(name)
        stem = filename.stem if filename.suffix else filename.name
        formats = [filename.suffix.lstrip(".")] if filename.suffix else self.formats

        csv_path = self._csv_path(stem, csv_save_path) if save_csv else None
        self._apply_labels(fig, title, subplot_titles, xlabel, ylabel, default_title)
        fig.tight_layout()
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            for extension in formats:
                path = self.output_dir / f"{stem}.{extension}"
                fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
                logger.info("Saved %s", path)
        if csv_path is not None and data is not None:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(csv_path, index=False)
            logger.info("Saved %s", csv_path)
        if self.show:
            plt.show()
            return None  # avoid a second copy of the figure in notebooks
        plt.close(fig)
        return fig

    @staticmethod
    def _dataset_colors(names) -> dict[str, tuple]:
        names = sorted(names)
        return dict(zip(names, plt.cm.tab10(np.linspace(0, 1, max(len(names), 1)))))

    def _condition_lines(self, ax, summary, name: str, clip_lower: bool = False, **line_kwargs) -> None:
        for condition in self.conditions:
            sub = summary[summary["Condition"] == condition].sort_values("hour_bin")
            if sub.empty:
                continue
            color = self.colors.get(condition, "black")
            mean, std = sub[f"{name}_mean"], sub[f"{name}_std"].fillna(0)
            ax.plot(sub["hour_bin"], mean, color=color, marker="o", linewidth=2, label=condition, **line_kwargs)
            lower = (mean - std).clip(lower=0) if clip_lower else mean - std
            ax.fill_between(
                sub["hour_bin"].to_numpy(), lower.to_numpy(), (mean + std).to_numpy(),
                color=color, alpha=0.2, linewidth=0,
            )

    @staticmethod
    def _style(ax, title: str, ylabel: str, xlabel: str = "Time (hours)", legend_title: str = "Condition") -> None:
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.4)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(title=legend_title, fontsize=10)

    def feature_scatter(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                        title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Scatter of area ratio versus intensity ratio, coloured by dataset."""
        table = results.feature_table([AREA_RATIO_COL, INTENSITY_RATIO_COL])
        colors = self._dataset_colors(table["Dataset"].unique())
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, sub in table.groupby("Dataset"):
            ax.scatter(sub[AREA_RATIO_COL], sub[INTENSITY_RATIO_COL], s=1, alpha=0.7,
                       color=colors[name], label=name, rasterized=True)
        ax.set_xlabel(f"Area ratio of cell to cell {self.lag} frames before")
        ax.set_ylabel(f"Intensity ratio of cell to cell {self.lag} frames before")
        ax.legend(title="Dataset", markerscale=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(True, linestyle="--", alpha=0.3)
        return self._finish(fig, "feature_scatter", data=table,
                            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)

    def feature_histograms(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                           title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Histogram grid: one row per feature, one column per dataset."""
        settings = self.config["histograms"]
        features, limits, bins = settings["features"], settings["limits"], settings["bins"]
        table = results.feature_table(features)
        names = list(results.datasets)
        colors = self._dataset_colors(names)
        fig, axes = plt.subplots(len(features), len(names), figsize=(3.6 * len(names), 2.8 * len(features)), squeeze=False)
        for row, feature in enumerate(features):
            for col, name in enumerate(names):
                ax = axes[row, col]
                ax.hist(table.loc[table["Dataset"] == name, feature].dropna(), bins=bins,
                        color=colors[name], edgecolor="black", linewidth=0.3, alpha=0.85)
                ax.set_title(f"{name} - {feature}", fontsize=9, fontweight="bold")
                ax.set_ylabel("Count", fontsize=8)
                ax.grid(True, linestyle="--", alpha=0.3)
                if feature in limits:
                    ax.set_xlim(limits[feature])
        return self._finish(fig, "feature_histograms", "Feature distributions per dataset", data=table,
                            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)

    def feature_overlays(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                         title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Density overlays of each feature across datasets."""
        settings = self.config["histograms"]
        features, limits = settings["features"], settings["limits"]
        table = results.feature_table(features)
        colors = self._dataset_colors(results.datasets)
        fig, axes = plt.subplots(1, len(features), figsize=(5.5 * len(features), 5), squeeze=False)
        for ax, feature in zip(axes[0], features):
            for name, sub in table.groupby("Dataset"):
                condition = results.datasets[name].condition
                ax.hist(sub[feature].dropna(), bins=150, density=True, histtype="step", linewidth=2,
                        color=colors[name], label=f"{name} ({condition})")
            ax.set_title(f"Overlay: {feature}", fontsize=12, fontweight="bold")
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")
            ax.legend(fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.3)
            if feature in limits:
                ax.set_xlim(limits[feature])
        return self._finish(fig, "feature_overlays", "Density overlay across datasets", data=table,
                            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)

    def _two_panel_condition_plot(self, table, columns, titles, default_ylabel, name, suptitle=None, **save):
        summary = condition_summary(table, columns)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
        for ax, column, title in zip(axes, columns, titles):
            self._condition_lines(ax, summary, column)
            self._style(ax, title, default_ylabel)
        return self._finish(fig, name, suptitle, data=summary, **save)

    def gated_counts(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                     title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Raw gated appearance/disappearance counts per hour by condition."""
        return self._two_panel_condition_plot(
            results.gated_hourly, ["appearances", "disappearances"],
            ["Gated appearance events", "Gated disappearance events"], "Event count / hour", "gated_counts",
            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel,
        )

    def normalized_gated_counts(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                                title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Gated event counts per valid cell and hour by condition."""
        return self._two_panel_condition_plot(
            results.gated_hourly, ["app_norm", "disapp_norm"],
            ["Normalized appearance events", "Normalized disappearance events"],
            "Events / mean valid cells per hour", "normalized_gated_counts",
            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel,
        )

    def classified_by_dataset(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                              title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Classified event counts per hour for each dataset."""
        table = results.classified_hourly
        names = sorted(table["Dataset"].unique())
        fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5), sharey=True, squeeze=False)
        for ax, name in zip(axes[0], names):
            sub = table[table["Dataset"] == name].sort_values("hour_bin")
            for event_class in TARGET_CLASSES:
                ax.plot(sub["hour_bin"], sub[event_class], marker="o", linewidth=2, label=CLASS_LABELS[event_class])
            self._style(ax, name, "Event count / hour", legend_title="Event class")
        data = table[["Dataset", "Condition", "hour_bin", "total_cells", *TARGET_CLASSES]]
        return self._finish(fig, "classified_by_dataset", data=data,
                            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)

    def classified_by_condition(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                                title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Classified event counts per hour by condition."""
        summary = condition_summary(results.classified_hourly, TARGET_CLASSES)
        fig, axes = plt.subplots(1, len(TARGET_CLASSES), figsize=(5.5 * len(TARGET_CLASSES), 5), sharey=True)
        for ax, event_class in zip(axes, TARGET_CLASSES):
            self._condition_lines(ax, summary, event_class)
            self._style(ax, CLASS_LABELS[event_class], "Event count / hour")
        return self._finish(fig, "classified_by_condition", data=summary,
                            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)

    def normalized_classified_by_condition(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                                           title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Successful events per valid cell and hour by condition."""
        return self._two_panel_condition_plot(
            results.classified_hourly, ["succ_app_norm", "succ_disapp_norm"],
            ["Normalized successful appearances", "Normalized successful disappearances"],
            "Events / mean valid cells per hour", "normalized_classified_by_condition",
            "Confirmed cell appearances and disappearances",
            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel,
        )

    def normalized_classified_by_dataset(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                                         title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Successful events per valid cell and hour for each dataset."""
        table = results.classified_hourly
        colors = self._dataset_colors(table["Dataset"].unique())
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
        for ax, column, title in zip(
            axes, ["succ_app_norm", "succ_disapp_norm"],
            ["Normalized successful appearances", "Normalized successful disappearances"],
        ):
            for name in sorted(colors):
                sub = table[table["Dataset"] == name].sort_values("hour_bin")
                condition = sub["Condition"].iloc[0]
                ax.plot(sub["hour_bin"], sub[column], linestyle="-" if condition == self.conditions[0] else "--",
                        color=colors[name], marker="o", markersize=4, linewidth=1.8, label=f"{name} ({condition})")
            self._style(ax, title, "Events / mean valid cells per hour", legend_title="Dataset")
            ax.legend(title="Dataset", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        data = table[["Dataset", "Condition", "hour_bin", "total_cells", "successful appearance",
                      "successful disappearance", "succ_app_norm", "succ_disapp_norm"]]
        return self._finish(fig, "normalized_classified_by_dataset", "Dataset-level normalized event trajectories",
                            data=data, plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)

    def track_fragments(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                        title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Hourly counts of short track fragments by track start time."""
        table = results.fragments_hourly
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
        for ax, column, title in zip(axes, ["count_lt_5", "count_lt_10"],
                                     ["Track fragments (< 5 frames)", "Track fragments (< 10 frames)"]):
            for name, sub in table.groupby("Dataset"):
                sub = sub.sort_values("hour_bin")
                ax.plot(sub["hour_bin"], sub[column], marker="o", linewidth=2, label=name)
            self._style(ax, title, "Fragment count / hour", "Track start time (hours)", "Dataset")
        return self._finish(fig, "track_fragments", "Hourly track fragment counts", data=table,
                            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)

    def appearance_disappearance_ratio(self, results, plot_filename=None, save_csv=False, csv_save_path=None,
                                       title=None, subplot_titles=None, xlabel=None, ylabel=None) -> plt.Figure:
        """Hourly ratio of successful appearances to disappearances by condition."""
        summary = condition_summary(results.ratio_table, ["appearance_disappearance_ratio"])
        fig, ax = plt.subplots(figsize=(10, 6))
        self._condition_lines(ax, summary, "appearance_disappearance_ratio", clip_lower=True)
        ax.axhline(1.0, color="black", linestyle=":", linewidth=1.4, label="Equal appearances and disappearances")
        ax.set_ylim(bottom=0)
        self._style(ax, "Hourly ratio of successful appearances to disappearances",
                    "Successful appearances / successful disappearances")
        return self._finish(fig, "appearance_disappearance_ratio", data=summary,
                            plot_filename=plot_filename, save_csv=save_csv, csv_save_path=csv_save_path,
                            title=title, subplot_titles=subplot_titles, xlabel=xlabel, ylabel=ylabel)
