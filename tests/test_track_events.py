"""Track-based appearances and disappearances on a synthetic two-dataset example (see conftest.py)."""
import json

import numpy as np
import pandas as pd
import tifffile as tiff

from cellbebop import (
    AnalysisConfig,
    FluctuationPipeline,
    FluctuationPlotter,
    ManualReview,
    paint_label_values,
)
from cellbebop.classification import group_consecutive_events
from cellbebop.cli import main
from cellbebop.config import ConfigError


def test_group_consecutive_events():
    groups = group_consecutive_events([3, 4, 5, 9, 10, 20])
    assert [(g["start"], g["last"]) for g in groups] == [(3, 5), (9, 10), (20, 20)]
    assert group_consecutive_events([]) == []


def test_config_validation(synthetic_config):
    bad = json.loads(json.dumps(synthetic_config))
    bad["datasets"]["MO-A"]["condition"] = "UNKNOWN"
    try:
        AnalysisConfig(bad)
    except ConfigError:
        pass
    else:
        raise AssertionError("invalid condition should be rejected")


def test_pipeline_classifies_expected_events(synthetic_config):
    config = AnalysisConfig(synthetic_config)
    results = FluctuationPipeline(config, show_progress=False).run()
    events = results.datasets["CTRL-A"].events

    appearance = events[events["event_class"] == "successful appearance"]
    disappearance = events[events["event_class"] == "successful disappearance"]
    assert appearance[["TRACK_ID", "FRAME"]].values.tolist() == [[1, 7]]
    assert disappearance[["TRACK_ID", "FRAME"]].values.tolist() == [[2, 49]]
    assert not (events["event_class"] == "fluctuating").any()

    hourly = results.classified_hourly
    ctrl = hourly[hourly["Dataset"] == "CTRL-A"]
    assert ctrl["successful appearance"].sum() == 1
    assert ctrl["successful disappearance"].sum() == 1
    assert (results.fragments_hourly["count_lt_5"] == 0).all()


def test_fragment_probability_excludes_cells(synthetic_config, tmp_path):
    inference = tmp_path / "inference.csv"
    pd.DataFrame(
        {"T": [20], "Y": [8], "X": [8], "prob_metaphase": [0.0], "prob_daughter_cell": [0.0], "prob_cell_fragments": [0.95]}
    ).to_csv(inference, index=False)
    synthetic_config["datasets"]["CTRL-A"]["inference_csv"] = str(inference)
    config = AnalysisConfig(synthetic_config)
    results = FluctuationPipeline(config, show_progress=False).run()
    classified = results.datasets["CTRL-A"].classified
    flagged = classified[(classified["FRAME"] == 20) & (classified["LABEL_INT"] == 1)]
    assert not flagged["is_valid_cell"].any()


def test_paint_label_values_roundtrip():
    seg = np.zeros((2, 4, 4), dtype=np.uint16)
    seg[:, :2, :2] = 3
    table = pd.DataFrame({"FRAME": [0, 1], "LABEL_INT": [3, 3], "value": [1.5, 2.5]})
    stack = paint_label_values(seg, table, "value", np.float32)
    assert stack[0, 0, 0] == 1.5 and stack[1, 1, 1] == 2.5 and stack[0, 3, 3] == 0


def test_ground_truth_and_review(synthetic_config):
    config = AnalysisConfig(synthetic_config)
    pipeline = FluctuationPipeline(config, show_progress=False)
    results = pipeline.run()

    evaluation = pipeline.evaluate_ground_truth(results)
    per_dataset = evaluation.per_dataset.set_index("event_type")
    assert per_dataset.loc["appearance", "true_positives"] == 1
    assert per_dataset.loc["disappearance", "ground_truth_events"] == 2
    assert per_dataset.loc["disappearance", "true_positives"] == 1
    assert per_dataset.loc["disappearance", "false_negatives"] == 1

    review = ManualReview(config)
    samples = review.sample(results)
    key = ("CTRL-A", "appearance")
    assert len(samples[key]) == 1
    review.save_manifests()

    mask = np.zeros(pipeline.segmentation("CTRL-A").shape, dtype=np.uint8)
    row = samples[key].iloc[0]
    mask[int(row["T"]), int(row["Y"]), int(row["X"])] = 1
    label_path = review.label_path(*key)
    tiff.imwrite(label_path, mask)
    exported = review.export_labels(label_path, *key, mask.shape)
    assert exported["manual_label"].tolist() == ["TP"]
    summary = review.summarize_exports()
    assert summary.loc[0, "true_positives"] == 1


def test_cli_saves_plots_tables_and_tiffs(synthetic_config, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(synthetic_config))
    code = main([
        "--config", str(config_path), "--save-colorized-tiffs", "--save-one-hot-tiffs",
        "--ground-truth", "--review-samples", "-q",
    ])
    assert code == 0
    out = tmp_path / "out"
    assert (out / "plots" / "appearance_disappearance_ratio.png").is_file()
    assert (out / "plots" / "feature_histograms.png").is_file()
    assert (out / "tables" / "classified_hourly_counts.csv").is_file()
    assert (out / "tables" / "ground_truth_per_condition.csv").is_file()
    for name in ("area_ratio", "intensity_ratio", "gated_events", "classified_events"):
        assert (out / "tiffs" / f"CTRL-A_{name}.tif").is_file()

    classified = tiff.imread(out / "tiffs" / "CTRL-A_classified_events.tif")
    assert set(np.unique(classified)) >= {0, 1, 2}
    assert (tmp_path / "review" / "CTRL-A_appearance_review.csv").is_file()


def test_plotter_respects_toggles(synthetic_config, tmp_path):
    synthetic_config["plots"] = {"gated_counts": True, "feature_scatter": False}
    config = AnalysisConfig(synthetic_config)
    results = FluctuationPipeline(config, show_progress=False).run()
    figures = FluctuationPlotter(config, tmp_path / "plots").render_all(results)
    assert "feature_scatter" not in figures and "gated_counts" in figures


def test_plot_csv_and_filename(synthetic_config, tmp_path):
    config = AnalysisConfig(synthetic_config)
    results = FluctuationPipeline(config, show_progress=False).run()

    plotter = FluctuationPlotter(config, tmp_path / "plots")
    plotter.gated_counts(results, plot_filename="my_gated", save_csv=True)
    assert (tmp_path / "plots" / "my_gated.png").is_file()
    assert (tmp_path / "plots" / "my_gated.csv").is_file()

    csv_dir = tmp_path / "csv"
    FluctuationPlotter(config).feature_scatter(results, save_csv=True, csv_save_path=csv_dir)
    assert {"Dataset", "area_ratio", "intensity_ratio"} <= set(pd.read_csv(csv_dir / "feature_scatter.csv").columns)


def test_custom_titles_and_labels(synthetic_config):
    config = AnalysisConfig(synthetic_config)
    results = FluctuationPipeline(config, show_progress=False).run()
    plotter = FluctuationPlotter(config)

    fig = plotter.gated_counts(
        results, title="Main", subplot_titles=["A", None], xlabel="Hours", ylabel=["Count", "Other"]
    )
    assert fig._suptitle.get_text() == "Main"
    assert [ax.get_title() for ax in fig.axes] == ["A", "Gated disappearance events"]
    assert [ax.get_xlabel() for ax in fig.axes] == ["Hours", "Hours"]
    assert [ax.get_ylabel() for ax in fig.axes] == ["Count", "Other"]

    single = plotter.appearance_disappearance_ratio(results, title="Ratio")
    assert single.axes[0].get_title() == "Ratio"
    assert plotter.feature_scatter(results).axes[0].get_xlabel().startswith("Area ratio")


def test_total_cells_is_mean_of_frame_sums(synthetic_config):
    config = AnalysisConfig(synthetic_config)
    pipeline = FluctuationPipeline(config, show_progress=False)
    results = pipeline.run()
    gated = results.datasets["CTRL-A"].classified

    per_frame = gated.groupby("FRAME")["is_valid_cell"].sum()
    expected = per_frame.groupby(per_frame.index // 60).mean()
    hourly = results.gated_hourly
    for result in results.datasets.values():
        assert result.gated_hourly["total_cells"].tolist() == expected.tolist()
        assert result.classified_hourly["total_cells"].tolist() == expected.tolist()
    assert hourly["app_norm"].eq(hourly["appearances"] / hourly["total_cells"]).all()


def test_hourly_tables_are_limited_to_analysis_window(synthetic_config):
    synthetic_config["aggregation"] = {"frames_per_hour": 20}   # 60 frames = 3 hour bins
    synthetic_config["analysis_window"] = {"max_hours": 2}
    config = AnalysisConfig(synthetic_config)
    assert config.max_frames == 40
    results = FluctuationPipeline(config, show_progress=False).run()
    for table in (results.gated_hourly, results.classified_hourly, results.fragments_hourly):
        assert set(table["hour_bin"]) <= {0, 1}
    # The disappearance at frame 49 lies outside the window; the appearance at frame 7 inside.
    ctrl = results.classified_hourly[results.classified_hourly["Dataset"] == "CTRL-A"]
    assert ctrl["successful appearance"].sum() == 1
    assert ctrl["successful disappearance"].sum() == 0
