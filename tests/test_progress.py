"""Progress reporting must not change results, and must be silent when switched off."""
import numpy as np
import pandas as pd
import pytest

from cellbebop.config import AnalysisConfig
from cellbebop.inference import CLASS_NAMES, predict_actions
from cellbebop.pipeline import FluctuationPipeline
from cellbebop.stability import classify_stability, nucleus_membrane_ratio


def test_training_sets_are_identical_with_progress(capsys):
    pytest.importorskip("sklearn")
    from cellbebop.training import build_training_sets

    image = np.random.default_rng(0).integers(0, 1000, (12, 80, 80, 2)).astype(np.uint16)
    points = pd.DataFrame({"T": [2, 3, 4, 5, 6, 0], "Y": [40] * 6, "X": [30, 32, 34, 36, 38, 40]})
    datasets = {name: (image, {cls: points for cls in CLASS_NAMES}) for name in ("A", "B")}
    quiet = build_training_sets(datasets)
    assert capsys.readouterr().out == ""
    verbose = build_training_sets(datasets, verbose=True)
    printed = capsys.readouterr().out
    assert "[2/2] B" in printed and "Cutting patches" in printed and "Augmenting" in printed
    for a, b in zip(quiet, verbose):
        assert np.array_equal(a, b)


def test_frame_loops_are_identical_with_progress(capsys):
    labels = np.zeros((6, 60, 60), dtype=np.uint16)
    labels[:, 28:33, 28:33] = 1
    predictions = pd.DataFrame({"T": [0], "Y": [30], "X": [30], "prob_cell_fragments": [0.0],
                                "prob_metaphase": [0.0], "prob_daughter_cell": [0.0]})

    class Model:
        def predict(self, patches, verbose=0):
            return np.tile([0.1, 0.2, 0.3, 0.4], (len(patches), 1))

    calls = {
        "Classifying stability": lambda v: classify_stability(labels, labels, predictions, 0.5, verbose=v).frames,
        "Nucleus/membrane ratio": lambda v: nucleus_membrane_ratio(labels, labels, predictions, 0.5, verbose=v),
        "Predicting classes": lambda v: predict_actions(np.zeros((6, 60, 60, 2)), labels, Model(), verbose=v),
    }
    for description, call in calls.items():
        quiet = call(False)
        assert capsys.readouterr().out == ""
        verbose = call(True)
        assert description in capsys.readouterr().out
        pd.testing.assert_frame_equal(quiet, verbose)


def test_pipeline_reports_only_when_asked(synthetic_config, capsys):
    FluctuationPipeline(AnalysisConfig(synthetic_config), show_progress=False).run()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    FluctuationPipeline(AnalysisConfig(synthetic_config), show_progress=True).run()
    printed = capsys.readouterr().out
    assert "[1/" in printed and "Quantifying" in printed and "Classifying events" in printed
