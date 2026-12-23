"""Run the track-based appearance/disappearance analysis without installing the package.

Usage (from the repository folder):
    python scripts/run_track_events.py --config configs/paper_analysis.json

Same options as the ``cellbebop-track-events`` command; see ``--help``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cellbebop.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
