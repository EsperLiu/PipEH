from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from waterpipe_vibration import (
    ElectromagneticHarvesterProperties,
    MechanicalProperties,
    MechanicalUpperBoundProperties,
    NumericalControls,
    PipeProperties,
    SimulationCase,
    WaterProperties,
    generate_dataset,
    load_dataset_plan,
    simulate_electromagnetic_harvester,
    simulate_case,
    simulate_mechanical_upper_bound,
)
from waterpipe_vibration.dataset import _realisation_seed
from waterpipe_vibration.hydraulics import flow_state
from waterpipe_vibration.wall_pressure import lysak_point_pressure_psd


def _pipe() -> PipeProperties:
    return PipeProperties(
        length_m=2.8,
        inner_diameter_m=0.025,
        wall_thickness_m=0.002,
        material_density_kg_m3=8000.0,
        youngs_modulus_pa=193e9,
    )


def _fast_case() -> SimulationCase:
    return SimulationCase(
        name="test",
        flow_rate_lph=1000.0,
        water=WaterProperties.freshwater_20c(),
        pipe=_pipe(),
        mechanics=MechanicalProperties(sensor_x_m=1.4),
        numerics=NumericalControls(
            duration_s=0.5,
            settling_s=0.1,
            integration_dt_s=0.002,
            output_sample_rate_hz=100,
            n_beam_elements=10,
            max_modal_frequency_hz=160.0,
            seed=17,
        ),
    )


def test_explicit_sensor_location_does_not_conflict_with_default() -> None:
    assert MechanicalProperties(sensor_x_m=1.4).sensor_position_m(_pipe()) == 1.4
    assert MechanicalProperties().sensor_position_m(_pipe()) == 1.4


def test_laminar_or_transition_case_is_marked_inapplicable() -> None:
    state = flow_state(100.0, _pipe(), WaterProperties.freshwater_20c())
    assert not state.applicable
    assert "below 4,000" in state.applicability_message


def test_cited_pressure_spectrum_is_finite_and_nonnegative() -> None:
    water = WaterProperties.freshwater_20c()
    state = flow_state(1000.0, _pipe(), water)
    spectrum = lysak_point_pressure_psd(
        np.array([0.0, 1.0, 10.0, 50.0]), _pipe(), water, state,
    )
    assert spectrum[0] == 0.0
    assert np.all(np.isfinite(spectrum))
    assert np.all(spectrum >= 0.0)
    assert spectrum[1] > 0.0


def test_simulation_returns_requested_sample_count_and_traceability() -> None:
    result = simulate_case(_fast_case())
    assert len(result.acceleration) == 50
    assert list(result.acceleration.columns) == [
        "time_s", "ay_ms2", "az_ms2", "flow_rate_lph", "case_name", "seed",
    ]
    assert result.transverse_rms_ms2 > 0.0
    assert result.metadata["output"]["trace_type"] == "two_axis_transverse_acceleration"
    assert result.metadata["output"]["trace_dimension"] == 2
    assert result.metadata["expected_transverse_rms_output_band_ms2"] > 0.0
    assert "published_constants" in result.metadata["forcing_model"]["point_pressure_psd"]


def test_dataset_writer_records_inapplicable_flow_without_a_fake_signal(tmp_path: Path) -> None:
    plan = load_dataset_plan(Path(__file__).parent / "fixtures" / "tiny_plan.yaml")
    result = generate_dataset(plan, tmp_path / "run", make_plots=False)
    manifest = result.manifest.set_index("flow_rate_lph")
    assert manifest.loc[1000.0, "status"] == "simulated"
    assert manifest.loc[100.0, "status"] == "not_simulated"
    assert len(result.signal_paths) == 1
    assert (result.output_dir / "run_metadata.json").is_file()
    assert (result.output_dir / "manifest.csv").is_file()
    with pytest.raises(FileExistsError):
        generate_dataset(plan, result.output_dir, make_plots=False)
    resumed = generate_dataset(plan, result.output_dir, make_plots=False, resume=True)
    assert len(resumed.signal_paths) == 1
    assert resumed.manifest["status"].tolist() == ["simulated", "not_simulated"]


def test_dataset_derives_reproducible_independent_case_seeds(tmp_path: Path) -> None:
    loaded = load_dataset_plan(Path(__file__).parent / "fixtures" / "tiny_plan.yaml")
    scenario = replace(loaded.scenarios[0], flow_rates_lph=(1000.0, 2000.0))
    plan = replace(loaded, scenarios=(scenario,))
    base_seed = scenario.seeds[0]

    first = _realisation_seed(base_seed, scenario, 1000.0, plan.seed_strategy)
    second = _realisation_seed(base_seed, scenario, 2000.0, plan.seed_strategy)
    assert first == _realisation_seed(base_seed, scenario, 1000.0, plan.seed_strategy)
    assert first != second
    assert _realisation_seed(
        base_seed, scenario, 1000.0, "common_random_numbers",
    ) == base_seed

    result = generate_dataset(plan, tmp_path / "independent", make_plots=False)
    manifest = result.manifest.sort_values("flow_rate_lph").reset_index(drop=True)
    assert manifest["base_seed"].tolist() == [base_seed, base_seed]
    assert manifest["realisation_seed"].tolist() == [first, second]
    assert manifest["seed_strategy"].tolist() == ["independent_case", "independent_case"]
    for signal_path, expected_seed in zip(result.signal_paths, (first, second)):
        trace = pd.read_csv(signal_path)
        assert trace["seed"].unique().tolist() == [expected_seed]
        metadata_path = result.output_dir / "metadata" / f"{signal_path.stem}.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["random_realisation"]["base_seed"] == base_seed
        assert metadata["random_realisation"]["realisation_seed"] == expected_seed


def test_documented_example_plan_loads_with_yaml_scientific_notation() -> None:
    example = Path(__file__).parents[1] / "examples" / "dataset.yaml"
    plan = load_dataset_plan(example)
    assert len(plan.scenarios) == 2
    assert plan.scenarios[0].pipe.youngs_modulus_pa == 193e9


def _sinusoidal_two_axis_trace() -> pd.DataFrame:
    time_s = np.arange(0.0, 2.0, 0.01)
    return pd.DataFrame({
        "time_s": time_s,
        "ay_ms2": 0.1 * np.sin(2.0 * np.pi * 20.0 * time_s),
        "az_ms2": np.zeros_like(time_s),
    })


def test_legacy_mechanical_upper_bound_reproduces_notebook_parameters() -> None:
    properties = MechanicalUpperBoundProperties(
        proof_mass_kg=0.001,
        resonant_frequency_hz=20.0,
        quality_factor=10.0,
        travel_limit_m=0.01,
    )
    assert properties.spring_stiffness_n_m == pytest.approx(15.791367, rel=1e-6)
    assert properties.total_damping_n_s_m == pytest.approx(0.01256637, rel=1e-6)

    result = simulate_mechanical_upper_bound(_sinusoidal_two_axis_trace(), properties)
    assert list(result.trace.columns) == [
        "time_s", "base_acceleration_ms2", "relative_displacement_m",
        "relative_velocity_ms", "mechanical_upper_bound_power_w",
    ]
    assert (result.trace["mechanical_upper_bound_power_w"] >= 0.0).all()
    assert result.energy_j > 0.0
    assert result.metadata["model"]["name"] == "legacy base-excited mechanical upper-bound model"


def test_energy_harvester_projection_and_travel_flag_are_physical() -> None:
    trace = _sinusoidal_two_axis_trace()
    properties = MechanicalUpperBoundProperties(
        proof_mass_kg=0.001,
        resonant_frequency_hz=20.0,
        quality_factor=10.0,
        travel_limit_m=1e-9,
    )
    y_result = simulate_mechanical_upper_bound(trace, properties)
    z_result = simulate_mechanical_upper_bound(
        trace, properties, transverse_axis_angle_deg=90.0,
    )
    unlimited = simulate_mechanical_upper_bound(
        trace,
        MechanicalUpperBoundProperties(
            proof_mass_kg=0.001,
            resonant_frequency_hz=20.0,
            quality_factor=10.0,
        ),
    )
    assert y_result.metadata["result"]["travel_limit_exceeded"]
    assert np.max(np.abs(y_result.trace["relative_displacement_m"])) == pytest.approx(
        np.max(np.abs(unlimited.trace["relative_displacement_m"])),
    )
    assert np.allclose(z_result.trace["base_acceleration_ms2"], 0.0, atol=1e-14)
    assert z_result.energy_j == pytest.approx(0.0, abs=1e-20)


def test_coupled_electromagnetic_harvester_returns_load_power() -> None:
    properties = ElectromagneticHarvesterProperties(
        proof_mass_kg=0.001,
        resonant_frequency_hz=20.0,
        mechanical_damping_ratio=0.01,
        coil_inductance_h=0.005,
        coil_resistance_ohm=50.0,
        load_resistance_ohm=50.0,
        coupling_coefficient_v_s_m=1.0,
        travel_limit_m=0.01,
    )
    result = simulate_electromagnetic_harvester(_sinusoidal_two_axis_trace(), properties)
    assert list(result.trace.columns) == [
        "time_s", "base_acceleration_ms2", "relative_displacement_m",
        "relative_velocity_ms", "coil_current_a", "load_voltage_v",
        "load_power_w", "coil_copper_loss_w", "mechanical_damping_loss_w",
    ]
    assert (result.trace["load_power_w"] >= 0.0).all()
    assert result.energy_j > 0.0
    assert result.metadata["harvester"]["derived"]["spring_stiffness_n_m"] > 0.0
