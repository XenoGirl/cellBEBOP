"""Division CNN inference and division filtering on small synthetic examples."""
import numpy as np
import pandas as pd

from cellbebop.division_analysis import (
    classify_divisions,
    hourly_division_rates,
    pair_division_events,
    suppress_events,
)
from cellbebop.inference import predict_actions, predicted_class_events


def test_inference_centroids_boundary_and_probabilities():
    image = np.zeros((5, 60, 60, 2), dtype=np.uint16)
    labels = np.zeros((5, 60, 60), dtype=np.uint16)
    labels[2, 29:32, 29:32] = 1
    labels[2, 1:3, 1:3] = 2

    class Model:
        def predict(self, patches, verbose=0):
            assert patches.shape == (1, 5, 48, 48, 2)
            return np.array([[0.01, 0.95, 0.02, 0.02]])

    predictions = predict_actions(image, labels, Model())
    assert predictions["object_id"].tolist() == [1]
    assert predictions["pred_label"].tolist() == ["metaphase"]
    assert len(predicted_class_events(predictions, "metaphase", 0.9)) == 1
    assert predicted_class_events(predictions, "daughter_cell", 0.9).empty


def test_division_pairing_suppression_and_classification():
    metaphases = pd.DataFrame({"T": [2, 3, 8], "X": [5, 5, 50], "Y": [5, 5, 50], "pred_conf": [0.95, 0.91, 0.99]})
    daughters = pd.DataFrame({"T": [4, 4], "X": [4, 6], "Y": [5, 5], "pred_conf": [0.95, 0.96]})
    paired_m, paired_d = pair_division_events(metaphases, daughters)
    assert paired_m["T"].tolist() == [2, 3]
    kept = suppress_events(paired_m, radius=20, frames=5, keep="last")
    assert kept["T"].tolist() == [3]
    assert classify_divisions(kept, paired_d)["division_class"].tolist() == ["Symmetric"]
    cells = pd.DataFrame({"T": [0, 0, 1], "prob_cell_fragments": [0.0, 0.8, 0.0]})
    rates = hourly_division_rates(classify_divisions(kept, paired_d), cells)
    assert rates.loc[rates["division_class"] == "All", "normalized_rate"].iloc[0] == 1


def test_division_rates_respect_analysis_window():
    divisions = pd.DataFrame({"T": [10, 70], "division_class": ["Symmetric", "Asymmetric"]})
    cells = pd.DataFrame({"T": [10, 70], "prob_cell_fragments": [0.0, 0.0]})
    rates = hourly_division_rates(divisions, cells, frames_per_hour=60, max_frames=60)
    assert rates["hour_bin"].unique().tolist() == [0]
    assert rates.loc[rates["division_class"] == "All", "event_count"].tolist() == [1]
