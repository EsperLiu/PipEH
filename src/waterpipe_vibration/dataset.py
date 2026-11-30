"""Configuration-driven generation of auditable synthetic datasets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from .hydraulics import PressureModelApplicabilityError, flow_state
from .inputs import (
    MechanicalProperties,
    NumericalControls,
    PipeProperties,
    SimulationCase,
    WaterProperties,
)
from .simulation import SimulationResult, simulate_case
from .wall_pressure import published_model_metadata


@dataclass(frozen=True)
class Scenario:
    """One mechanical/water configuration evaluated at several flow/base-seeds."""

    name: str
    water: WaterProperties
    pipe: PipeProperties
    mechanics: MechanicalProperties
    numerics: NumericalControls
    flow_rates_lph: tuple[float, ...]
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Scenario name cannot be blank")
        if not self.flow_rates_lph or any(flow <= 0.0 for flow in self.flow_rates_lph):
            raise ValueError("flow_rates_lph must contain one or more positive values")
        if not self.seeds:
            raise ValueError("seeds must contain one or more integers")


@dataclass(frozen=True)
class DatasetPlan:
    """A collection of independently traceable physical scenarios."""

    scenarios: tuple[Scenario, ...]
    description: str = ""
    seed_strategy: str = "independent_case"

    def __post_init__(self) -> None:
        if not self.scenarios:
            raise ValueError("DatasetPlan must include at least one scenario")
        names = [scenario.name for scenario in self.scenarios]
        if len(set(names)) != len(names):
            raise ValueError("Scenario names must be unique")
        if self.seed_strategy not in {"independent_case", "common_random_numbers"}:
            raise ValueError(
                "seed_strategy must be 'independent_case' or 'common_random_numbers'"
            )


@dataclass(frozen=True)
class DatasetResult:
    """Paths and manifest created by :func:`generate_dataset`."""

    output_dir: Path
    manifest: pd.DataFrame
    signal_paths: tuple[Path, ...]


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a YAML mapping")
    return dict(value)


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge explicit scenario values over defaults."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(dict(result[key]), dict(value))
        else:
            result[key] = value
    return result


def _validate_keys(mapping: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"Unknown {label} keys: {sorted(unknown)}")


def _normalise_flow_values(value: Any, label: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of positive L/h values")
    values = tuple(float(item) for item in value)
    if not values or any(item <= 0.0 for item in values):
        raise ValueError(f"{label} must contain one or more positive values")
    return values


def _normalise_seeds(value: Any, fallback: int, label: str) -> tuple[int, ...]:
    if value is None:
        return (int(fallback),)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of integer base seeds")
    values = tuple(int(item) for item in value)
    if not values:
        raise ValueError(f"{label} cannot be empty")
    return values


def _scenario_from_mapping(
    raw: Mapping[str, Any],
    defaults: Mapping[str, Any],
    index: int,
) -> Scenario:
    allowed = {
        "name", "water", "pipe", "mechanics", "numerics", "flow_rates_lph", "seeds",
    }
    _validate_keys(raw, allowed, f"scenario {index}")
    merged = _merge(defaults, raw)
    name = str(merged.get("name", f"scenario_{index + 1}"))
    water = WaterProperties(**_mapping(merged.get("water"), "water"))
    pipe = PipeProperties(**_mapping(merged.get("pipe"), "pipe"))
    mechanics = MechanicalProperties(**_mapping(merged.get("mechanics"), "mechanics"))
    numerics = NumericalControls(**_mapping(merged.get("numerics"), "numerics"))
    flow_rates = _normalise_flow_values(merged.get("flow_rates_lph"), "flow_rates_lph")
    seeds = _normalise_seeds(merged.get("seeds"), numerics.seed, "seeds")
    return Scenario(name, water, pipe, mechanics, numerics, flow_rates, seeds)


def load_dataset_plan(path: str | Path) -> DatasetPlan:
    """Load an explicit YAML dataset plan.

    The preferred file shape has ``defaults`` plus a ``scenarios`` list. A
    simple one-scenario file containing the physical sections at the root is
    also accepted, so a first run does not require duplicated YAML structure.
    """
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    document = _mapping(raw, "dataset YAML")
    top_allowed = {
        "description", "defaults", "scenarios", "name", "water", "pipe",
        "mechanics", "numerics", "flow_rates_lph", "seeds", "seed_strategy",
    }
    _validate_keys(document, top_allowed, "top-level")
    description = str(document.get("description", ""))
    seed_strategy = str(document.get("seed_strategy", "independent_case"))
    if "defaults" in document:
        defaults = _mapping(document["defaults"], "defaults")
        default_allowed = {
            "name", "water", "pipe", "mechanics", "numerics", "flow_rates_lph", "seeds",
        }
        _validate_keys(defaults, default_allowed, "defaults")
        scenarios_raw = document.get("scenarios")
        if not isinstance(scenarios_raw, list) or not scenarios_raw:
            raise ValueError("scenarios must be a non-empty YAML list when defaults is used")
        scenarios = tuple(
            _scenario_from_mapping(_mapping(value, f"scenarios[{index}]"), defaults, index)
            for index, value in enumerate(scenarios_raw)
        )
    else:
        if "scenarios" in document:
            raise ValueError("Use defaults with scenarios, or supply one root scenario, not both")
        scenarios = (_scenario_from_mapping(document, {}, 0),)
    return DatasetPlan(
        scenarios=scenarios,
        description=description,
        seed_strategy=seed_strategy,
    )


def _safe_name(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return slug.strip(".-") or "case"


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value).__name__} to JSON")


def _case_seed_identity(scenario: Scenario, flow_lph: float) -> dict[str, Any]:
    """Return the canonical resolved case identity used for seed derivation."""
    numerics = asdict(scenario.numerics)
    # The configured numerical seed is the base seed, supplied separately below.
    numerics.pop("seed", None)
    return {
        "scenario": scenario.name,
        "flow_rate_lph": float(flow_lph),
        "water": asdict(scenario.water),
        "pipe": asdict(scenario.pipe),
        "mechanics": asdict(scenario.mechanics),
        "numerics": numerics,
    }


def _realisation_seed(
    base_seed: int,
    scenario: Scenario,
    flow_lph: float,
    seed_strategy: str,
) -> int:
    """Resolve a reproducible RNG seed for one declared simulation case.

    ``independent_case`` hashes the resolved case identity, so each condition
    receives a different stochastic realisation while remaining exactly
    reproducible. ``common_random_numbers`` is intentionally opt-in for paired
    numerical experiments where the same latent random sequence is desired.
    """
    if seed_strategy == "common_random_numbers":
        return int(base_seed)
    if seed_strategy != "independent_case":  # Defensive guard for direct callers.
        raise ValueError(f"Unsupported seed strategy: {seed_strategy}")
    payload = {
        "scheme": "waterpipe_vibration_case_seed_v1",
        "base_seed": int(base_seed),
        "case": _case_seed_identity(scenario, flow_lph),
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    digest = hashlib.blake2b(
        canonical,
        digest_size=8,
        person=b"wpv-seed-v1",
    ).digest()
    # Keep the result in unsigned 32-bit range. The signal CSV applies a compact
    # float format to all numeric columns, so this range preserves exact integer
    # seed values through CSV serialization and normal dataframe inference.
    return int.from_bytes(digest, byteorder="big") & ((1 << 32) - 1)


def _random_realisation_metadata(
    base_seed: int,
    realisation_seed: int,
    seed_strategy: str,
) -> dict[str, Any]:
    """Describe the relationship between a configured and applied RNG seed."""
    return {
        "seed_strategy": seed_strategy,
        "base_seed": int(base_seed),
        "realisation_seed": int(realisation_seed),
        "derivation": (
            "blake2b resolved-case identity, scheme "
            "waterpipe_vibration_case_seed_v1"
            if seed_strategy == "independent_case"
            else "base seed reused intentionally for paired common-random-number cases"
        ),
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _package_version() -> str:
    """Read installed package metadata, with a clear source-checkout fallback."""
    try:
        return version("waterpipe-vibration")
    except PackageNotFoundError:
        return "0.3.0+source-checkout"


def _run_metadata(plan: DatasetPlan) -> dict[str, Any]:
    """Build the stable run-level provenance record for a dataset plan."""
    return {
        "scientific_status": (
            "Conditional, physics-informed synthetic data; not a measurement, CFD "
            "result, or validated design/safety prediction."
        ),
        "description": plan.description,
        "package_version": _package_version(),
        "random_seed_policy": {
            "seed_strategy": plan.seed_strategy,
            "configured_seeds_are": "base seeds",
            "independent_case_scheme": "waterpipe_vibration_case_seed_v1",
        },
        "model": published_model_metadata(),
        "scenarios": [
            {
                "name": scenario.name,
                "water": asdict(scenario.water),
                "pipe": asdict(scenario.pipe),
                "mechanics": asdict(scenario.mechanics),
                "numerics": asdict(scenario.numerics),
                "flow_rates_lph": scenario.flow_rates_lph,
                "base_seeds": scenario.seeds,
            }
            for scenario in plan.scenarios
        ],
    }


def _json_normalised(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize tuples and NumPy values before comparing persisted metadata."""
    return json.loads(json.dumps(payload, default=_json_default, sort_keys=True))


def _result_manifest_row(
    scenario: Scenario,
    flow_lph: float,
    base_seed: int,
    realisation_seed: int,
    seed_strategy: str,
    result: SimulationResult,
    signal_path: Path,
    metadata_path: Path,
) -> dict[str, Any]:
    state = result.metadata["flow_state"]
    output = result.metadata["output"]
    return {
        "scenario": scenario.name,
        "flow_rate_lph": flow_lph,
        "base_seed": base_seed,
        "realisation_seed": realisation_seed,
        "seed_strategy": seed_strategy,
        "status": "simulated",
        "mean_velocity_m_s": state["mean_velocity_m_s"],
        "reynolds_number": state["reynolds_number"],
        "friction_velocity_m_s": state["friction_velocity_m_s"],
        "friction_reynolds_number": state["friction_reynolds_number"],
        "darcy_friction_factor": state["darcy_friction_factor"],
        "pressure_rms_output_band_pa": result.metadata[
            "pressure_rms_output_band_from_psd_pa"
        ],
        "expected_transverse_rms_ms2": result.metadata[
            "expected_transverse_rms_output_band_ms2"
        ],
        "realised_transverse_rms_ms2": output[
            "combined_transverse_realised_rms_ms2"
        ],
        "signal_file": str(signal_path.relative_to(signal_path.parents[1])),
        "metadata_file": str(metadata_path.relative_to(metadata_path.parents[1])),
        "message": state["applicability_message"],
    }


def _make_summary_plot(manifest: pd.DataFrame, figure_path: Path) -> None:
    """Plot realised/expected RMS by flow; omit inapplicable cases."""
    simulated = manifest.loc[manifest["status"] == "simulated"].copy()
    if simulated.empty:
        return
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    for scenario, rows in simulated.groupby("scenario", sort=True):
        grouped = rows.groupby("flow_rate_lph", sort=True)
        flows = grouped.size().index.to_numpy(dtype=float)
        realised = grouped["realised_transverse_rms_ms2"].mean().to_numpy()
        spread = grouped["realised_transverse_rms_ms2"].std().fillna(0.0).to_numpy()
        expected = grouped["expected_transverse_rms_ms2"].mean().to_numpy()
        axis.errorbar(
            flows, realised, yerr=spread, marker="o", capsize=3,
            label=f"{scenario}: realised (mean ± seed SD)",
        )
        axis.plot(flows, expected, "--", marker="x", label=f"{scenario}: expected")
    positive_rms = np.concatenate((
        simulated["realised_transverse_rms_ms2"].to_numpy(dtype=float),
        simulated["expected_transverse_rms_ms2"].to_numpy(dtype=float),
    ))
    positive_rms = positive_rms[np.isfinite(positive_rms) & (positive_rms > 0.0)]
    if positive_rms.size and positive_rms.max() / positive_rms.min() >= 100.0:
        # A broad geometry sweep can span orders of magnitude. A log scale keeps
        # the lowest-response scenario visible without altering stored values.
        axis.set_yscale("log")
    axis.set(
        xlabel="Flow rate (L/h)",
        ylabel="Combined transverse RMS acceleration (m/s²)",
        title="Conditional synthetic vibration response",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)


def generate_dataset(
    plan: DatasetPlan,
    output_dir: str | Path,
    *,
    make_plots: bool = True,
    resume: bool = False,
) -> DatasetResult:
    """Generate all requested condition/seed combinations without overwriting data.

    Each accepted case has its own CSV and JSON metadata. An inapplicable flow
    has a transparent manifest row but no artificial all-zero record. To avoid
    accidental loss of a prior simulation, a non-empty destination is refused.
    Set ``resume=True`` only to finish an interrupted run produced by the same
    resolved plan; existing complete case pairs are read, verified by run-level
    provenance, and never regenerated or overwritten.
    """
    output = Path(output_dir)
    provenance = _run_metadata(plan)
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(
                f"Output directory is not empty: {output}. Choose a new directory."
            )
        run_metadata_path = output / "run_metadata.json"
        if not run_metadata_path.is_file():
            raise FileExistsError(
                "Cannot resume: the non-empty output directory has no run_metadata.json."
            )
        existing_provenance = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        if _json_normalised(existing_provenance) != _json_normalised(provenance):
            raise ValueError(
                "Cannot resume: run_metadata.json does not match the requested dataset plan."
            )
    else:
        output.mkdir(parents=True, exist_ok=True)
        _write_json(output / "run_metadata.json", provenance)
    signals_dir = output / "signals"
    metadata_dir = output / "metadata"
    figures_dir = output / "figures"
    signals_dir.mkdir(exist_ok=True)
    metadata_dir.mkdir(exist_ok=True)
    if make_plots:
        figures_dir.mkdir(exist_ok=True)

    rows: list[dict[str, Any]] = []
    paths: list[Path] = []
    for scenario in plan.scenarios:
        for flow_lph in scenario.flow_rates_lph:
            for base_seed in scenario.seeds:
                realisation_seed = _realisation_seed(
                    base_seed, scenario, flow_lph, plan.seed_strategy,
                )
                case_name = (
                    f"{scenario.name}__flow_{flow_lph:g}_Lph"
                    f"__base_seed_{base_seed}__seed_{realisation_seed}"
                )
                case = SimulationCase(
                    name=case_name,
                    flow_rate_lph=flow_lph,
                    water=scenario.water,
                    pipe=scenario.pipe,
                    mechanics=scenario.mechanics,
                    numerics=replace(scenario.numerics, seed=realisation_seed),
                )
                stem = _safe_name(case_name)
                signal_path = signals_dir / f"{stem}.csv"
                metadata_path = metadata_dir / f"{stem}.json"
                if signal_path.exists() != metadata_path.exists():
                    raise FileExistsError(
                        "Cannot continue: a case has only one of its signal CSV or "
                        f"metadata JSON files: {stem}."
                    )
                if resume and signal_path.is_file() and metadata_path.is_file():
                    persisted_result = SimulationResult(
                        acceleration=pd.read_csv(signal_path),
                        metadata=json.loads(metadata_path.read_text(encoding="utf-8")),
                    )
                    paths.append(signal_path)
                    rows.append(_result_manifest_row(
                        scenario, flow_lph, base_seed, realisation_seed,
                        plan.seed_strategy, persisted_result, signal_path, metadata_path,
                    ))
                    continue
                state = flow_state(flow_lph, scenario.pipe, scenario.water)
                try:
                    result = simulate_case(case)
                except PressureModelApplicabilityError as error:
                    state_metadata = state.metadata()
                    rows.append({
                        "scenario": scenario.name,
                        "flow_rate_lph": flow_lph,
                        "base_seed": base_seed,
                        "realisation_seed": realisation_seed,
                        "seed_strategy": plan.seed_strategy,
                        "status": "not_simulated",
                        "mean_velocity_m_s": state_metadata["mean_velocity_m_s"],
                        "reynolds_number": state_metadata["reynolds_number"],
                        "friction_velocity_m_s": state_metadata["friction_velocity_m_s"],
                        "friction_reynolds_number": state_metadata["friction_reynolds_number"],
                        "darcy_friction_factor": state_metadata["darcy_friction_factor"],
                        "pressure_rms_output_band_pa": np.nan,
                        "expected_transverse_rms_ms2": np.nan,
                        "realised_transverse_rms_ms2": np.nan,
                        "signal_file": "",
                        "metadata_file": "",
                        "message": str(error),
                    })
                    continue
                result.acceleration.to_csv(signal_path, index=False, float_format="%.9g")
                result_metadata = dict(result.metadata)
                result_metadata["random_realisation"] = _random_realisation_metadata(
                    base_seed, realisation_seed, plan.seed_strategy,
                )
                result = SimulationResult(result.acceleration, result_metadata)
                _write_json(metadata_path, result.metadata)
                paths.append(signal_path)
                rows.append(_result_manifest_row(
                    scenario, flow_lph, base_seed, realisation_seed,
                    plan.seed_strategy, result, signal_path, metadata_path,
                ))

    manifest = pd.DataFrame(rows)
    manifest.to_csv(output / "manifest.csv", index=False, float_format="%.9g")
    if make_plots:
        _make_summary_plot(manifest, figures_dir / "rms_by_flow.png")
    return DatasetResult(output, manifest, tuple(paths))
