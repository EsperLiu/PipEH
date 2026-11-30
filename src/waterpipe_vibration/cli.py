"""Command-line entry point for the high-level dataset generator."""
from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import generate_dataset, load_dataset_plan


def _arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate an auditable synthetic water-pipe vibration dataset from "
            "a YAML plan. The underlying forcing model applies only to the "
            "stated fully developed turbulent-flow scope."
        )
    )
    parser.add_argument(
        "--config", required=True, type=Path,
        help="YAML dataset plan (see examples/dataset.yaml).",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="New or empty output directory; non-empty destinations are refused.",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Write CSV/JSON artifacts without the RMS summary figure.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help=(
            "Finish an interrupted run only when its existing run metadata matches "
            "this exact resolved plan; complete cases are reused, not overwritten."
        ),
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    """Run the configured plan and print a concise output summary."""
    args = _arguments(arguments)
    plan = load_dataset_plan(args.config)
    result = generate_dataset(
        plan, args.output, make_plots=not args.no_plots, resume=args.resume,
    )
    simulated = int((result.manifest["status"] == "simulated").sum())
    skipped = int((result.manifest["status"] == "not_simulated").sum())
    print(f"Dataset written to: {result.output_dir.resolve()}")
    print(f"Simulated cases: {simulated}; not simulated: {skipped}")
    print("See manifest.csv and run_metadata.json for traceability.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
