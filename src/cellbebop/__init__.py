"""cellBEBOP: quantification of cell behaviours in live-imaged tissue explants.

Modules, in the order of the paper's methods:

* :mod:`cellbebop.training`, :mod:`cellbebop.inference`: the division CNN.
* :mod:`cellbebop.division_analysis`: division filtering, classification and rates.
* :mod:`cellbebop.stability`: basal nuclear stability, object densities and tissue growth.
* :mod:`cellbebop.quantification`, :mod:`cellbebop.gating`, :mod:`cellbebop.classification`,
  :mod:`cellbebop.aggregation`, :mod:`cellbebop.pipeline`: track-based successful
  appearances and disappearances.
* :mod:`cellbebop.ground_truth`, :mod:`cellbebop.review`: validation of the detected events.

Settings are read from a JSON file with :class:`AnalysisConfig`.
"""
from .aggregation import HourlyAggregator, condition_summary
from .classification import TrackEventClassifier
from .config import AnalysisConfig, DatasetSpec
from .gating import EventGate
from .ground_truth import GroundTruthEvaluator
from .io import DatasetLoader, read_stack
from .pipeline import AnalysisResults, DatasetResult, FluctuationPipeline
from .plotting import FluctuationPlotter, plot_condition_timecourse, save_figure
from .quantification import TrackQuantifier
from .review import ManualReview
from .visualization import StackExporter, paint_label_values, show_event_stacks, show_metric_stacks

__version__ = "0.1.0"

__all__ = [
    "AnalysisConfig",
    "AnalysisResults",
    "DatasetLoader",
    "DatasetResult",
    "DatasetSpec",
    "EventGate",
    "FluctuationPipeline",
    "FluctuationPlotter",
    "GroundTruthEvaluator",
    "HourlyAggregator",
    "ManualReview",
    "StackExporter",
    "TrackEventClassifier",
    "TrackQuantifier",
    "condition_summary",
    "paint_label_values",
    "plot_condition_timecourse",
    "read_stack",
    "save_figure",
    "show_event_stacks",
    "show_metric_stacks",
]
