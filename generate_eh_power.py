#!/usr/bin/env python3
"""Batch-generate energy-harvesting traces from two-axis pipe acceleration CSVs.

The script intentionally requires a complete explicit harvester configuration.
It never selects a resonance, damping, coil, load, or coupling value from the
pipe signal itself.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from waterpipe_vibration import (
    ElectromagneticHarvesterProperties,
    MechanicalUpperBoundProperties,
    simulate_electromagnetic_harvester,
    simulate_mechanical_upper_bound,
)


def _arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate declared energy-harvester simulations from two-axis "
            "water-pipe acceleration CSV files."
        )
    )
    parser.add_argument(
        "--config", required=True, type=Path,
        help="YAML harvester plan; see examples/energy_harvesting_upper_bound.yaml.",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="New or empty destination directory for power artifacts.",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Write CSV/JSON artifacts without PNG figures.",
    )
    return parser.parse_args(arguments)


def _read_plan(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"Could not read EH plan {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"EH plan {path} is not valid YAML: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("EH plan must contain a YAML mapping")
    return payload


def _resolve_signal_directory(plan: dict[str, Any], config_path: Path) -> Path:
    raw = plan.get("input_signal_directory")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("EH plan requires input_signal_directory")
    path = Path(raw)
    if not path.is_absolute():
        path = config_path.parent / path
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"input_signal_directory is not a directory: {path}")
    return path


def _build_harvester(plan: dict[str, Any]) -> tuple[str, object]:
    model = plan.get("model")
    properties = plan.get("harvester")
    if not isinstance(properties, dict):
        raise ValueError("EH plan requires a harvester mapping")
    if model == "electromagnetic":
        return model, ElectromagneticHarvesterProperties(**properties)
    if model == "mechanical_upper_bound":
        return model, MechanicalUpperBoundProperties(**properties)
    raise ValueError(
        "model must be 'electromagnetic' or 'mechanical_upper_bound'"
    )


def _make_output_directory(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty EH output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)


def _case_value(trace: pd.DataFrame, column: str, fallback: Any) -> Any:
    if column not in trace or trace.empty:
        return fallback
    value = trace[column].iloc[0]
    return value.item() if hasattr(value, "item") else value


def _plot_outputs(summary: pd.DataFrame, output_dir: Path, power_label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    scale = 1e9
    fig, axis = plt.subplots(figsize=(9, 5))
    for scenario_name, group in summary.groupby("scenario_name", sort=False):
        ordered = group.sort_values("flow_rate_lph")
        axis.plot(
            ordered["flow_rate_lph"], ordered["average_power_w"] * scale,
            marker="o", linewidth=1.8, label=scenario_name,
        )
    axis.set_xlabel("Flow rate (L/h)")
    axis.set_ylabel(f"Mean {power_label} (nW, log scale)")
    axis.set_yscale("log")
    axis.set_title("Energy-harvesting simulation driven by pipe traces")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "average_power_vs_flow.png", dpi=180)
    plt.close(fig)

    chosen = summary.loc[summary["average_power_w"].idxmax()]
    trace = pd.read_csv(Path(chosen["power_trace_file"]))
    time_mask = trace["time_s"] <= min(2.0, float(trace["time_s"].iloc[-1]))
    trace = trace.loc[time_mask]
    power_column = str(chosen["power_trace_column"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(trace["time_s"], trace["base_acceleration_ms2"], color="#1f77b4")
    axes[0].set_ylabel("Base acceleration\n(m/s²)")
    axes[1].plot(trace["time_s"], trace["relative_displacement_m"] * 1e3, color="#2ca02c")
    axes[1].set_ylabel("Relative motion\n(mm)")
    axes[2].plot(trace["time_s"], trace[power_column] * scale, color="#d62728")
    axes[2].set_ylabel(f"{power_label}\n(nW)")
    axes[2].set_xlabel("Time (s)")
    fig.suptitle(
        f"Highest-mean-power case: {chosen['scenario_name']} "
        f"at {chosen['flow_rate_lph']:g} L/h"
    )
    for axis in axes:
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figure_dir / "representative_power_trace.png", dpi=180)
    plt.close(fig)


def main(arguments: list[str] | None = None) -> int:
    args = _arguments(arguments)
    plan = _read_plan(args.config)
    signal_dir = _resolve_signal_directory(plan, args.config)
    model, harvester = _build_harvester(plan)
    axis_angle_deg = float(plan.get("transverse_axis_angle_deg", 0.0))
    _make_output_directory(args.output)
    power_dir = args.output / "power_signals"
    metadata_dir = args.output / "metadata"
    power_dir.mkdir()
    metadata_dir.mkdir()
    signal_paths = sorted(signal_dir.glob("*.csv"))
    if not signal_paths:
        raise ValueError(f"No CSV traces found in {signal_dir}")

    if model == "electromagnetic":
        simulate = simulate_electromagnetic_harvester
        power_column = "load_power_w"
        power_label = "load power"
    else:
        simulate = simulate_mechanical_upper_bound
        power_column = "mechanical_upper_bound_power_w"
        power_label = "mechanical upper-bound power"

    summary_rows: list[dict[str, Any]] = []
    for signal_path in signal_paths:
        input_trace = pd.read_csv(signal_path)
        result = simulate(
            input_trace, harvester, transverse_axis_angle_deg=axis_angle_deg,
        )
        output_name = f"{signal_path.stem}__eh_power.csv"
        power_path = power_dir / output_name
        result.trace.to_csv(power_path, index=False)
        metadata = {
            **result.metadata,
            "source_signal_file": signal_path.name,
            "source_signal_directory": str(signal_dir),
        }
        (metadata_dir / f"{power_path.stem}.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8",
        )
        info = metadata["result"]
        case_name = _case_value(input_trace, "case_name", signal_path.stem)
        scenario_name = str(case_name).split("__flow_", maxsplit=1)[0]
        summary_rows.append({
            "source_signal_file": signal_path.name,
            "case_name": case_name,
            "scenario_name": scenario_name,
            "flow_rate_lph": _case_value(input_trace, "flow_rate_lph", float("nan")),
            "seed": _case_value(input_trace, "seed", float("nan")),
            "power_metric": info["power_metric"],
            "energy_j": info["energy_j"],
            "average_power_w": info["average_power_w"],
            "max_abs_relative_displacement_m": info["max_abs_relative_displacement_m"],
            "travel_limit_m": info["travel_limit_m"],
            "travel_limit_exceeded": info["travel_limit_exceeded"],
            "power_trace_file": str(power_path),
            "power_trace_column": power_column,
        })
    summary = pd.DataFrame(summary_rows).sort_values(
        ["scenario_name", "flow_rate_lph", "seed"], kind="stable",
    )
    summary.to_csv(args.output / "power_summary.csv", index=False)
    run_metadata = {
        "description": plan.get("description", ""),
        "model": model,
        "input_signal_directory": str(signal_dir),
        "transverse_axis_angle_deg": axis_angle_deg,
        "harvester": harvester.input_metadata(),
        "power_metric": power_label,
        "case_count": len(summary),
        "output_schema": {
            "power_signals": (
                "One time-history CSV per source acceleration signal, with pipe "
                "base acceleration, harvester relative motion, and power columns."
            ),
            "power_summary": "One row per source acceleration trace.",
        },
    }
    (args.output / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True), encoding="utf-8",
    )
    if not args.no_plots:
        _plot_outputs(summary, args.output, power_label)
    print(f"EH artifacts written to: {args.output.resolve()}")
    print(f"Processed traces: {len(summary)}")
    print(f"Power metric: {power_label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
