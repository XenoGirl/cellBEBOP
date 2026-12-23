"""Command line: run the track-based appearance/disappearance analysis and save plots and tables.

Example:
    cellbebop-track-events --config configs/paper_analysis.json --ground-truth
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="cellbebop-track-events",
        description="Detect successful appearances and disappearances of tracked nuclei and save plots and tables.",
    )
    parser.add_argument("--config", required=True, type=Path, help="Path to the JSON config.")
    parser.add_argument("--output-dir", type=Path, help="Override outputs.directory.")
    parser.add_argument("--datasets", nargs="+", help="Process only these dataset names.")
    parser.add_argument("--save-colorized-tiffs", action="store_true",
                        help="Save area/intensity change-ratio TIFF stacks.")
    parser.add_argument("--save-one-hot-tiffs", action="store_true",
                        help="Save gated and classified one-hot event TIFF stacks.")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving plots.")
    parser.add_argument("--no-tables", action="store_true", help="Skip saving summary CSV tables.")
    parser.add_argument("--ground-truth", action="store_true",
                        help="Evaluate against ground-truth annotations configured per dataset.")
    parser.add_argument("--review-samples", action="store_true",
                        help="Write random QC sampling manifests for manual review.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Reduce log output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the analysis.

    Args:
        argv: Command-line arguments; defaults to `sys.argv[1:]`.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    from .config import AnalysisConfig
    from .pipeline import FluctuationPipeline
    from .plotting import FluctuationPlotter
    from .review import ManualReview

    config = AnalysisConfig.from_file(args.config)
    if args.datasets:
        config = config.restricted_to(args.datasets)
    if args.output_dir:
        config.data["outputs"]["directory"] = str(args.output_dir.resolve())

    pipeline = FluctuationPipeline(config, show_progress=not args.quiet)
    results = pipeline.run(
        save_colorized_tiffs=True if args.save_colorized_tiffs else None,
        save_one_hot_tiffs=True if args.save_one_hot_tiffs else None,
    )

    output_dir = config.output_dir
    outputs = config["outputs"]
    if outputs["save_tables"] and not args.no_tables:
        results.save_tables(output_dir / "tables")
    if outputs["save_plots"] and not args.no_plots:
        FluctuationPlotter(config, output_dir / "plots", show=False).render_all(results)

    if args.ground_truth:
        evaluation = pipeline.evaluate_ground_truth(results)
        evaluation.per_dataset.to_csv(output_dir / "tables" / "ground_truth_per_dataset.csv", index=False)
        evaluation.per_condition.to_csv(output_dir / "tables" / "ground_truth_per_condition.csv", index=False)
        evaluation.matches.to_csv(output_dir / "tables" / "ground_truth_matches.csv", index=False)
        print(evaluation.per_condition.to_string(index=False))

    if args.review_samples:
        review = ManualReview(config)
        review.sample(results)
        review.save_manifests()

    print(f"Done. Outputs in {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
