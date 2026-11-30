"""Pressure-CSD projection and two-axis transverse structural response.

This module deliberately samples *modal forces*, not an arbitrary coarse wall
pressure grid.  The cited pressure spectrum and coherence are first projected
onto the pipe's bending modes, then one statistically equivalent stochastic
realisation is passed through the linear structural model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, signal

from .hydraulics import FlowState, flow_state, require_applicable
from .inputs import SimulationCase
from .structure import (
    BeamModel,
    build_beam_model,
    modal_acceleration,
    modal_dynamics_matrices,
    mode_shapes_at_positions,
    sensor_mode_weights,
)
from .wall_pressure import (
    CORCOS_ALPHA_CIRCUMFERENTIAL,
    CORCOS_ALPHA_STREAMWISE,
    lysak_point_pressure_psd,
    published_model_metadata,
)


MODEL_METHOD = "lysak2006_corcos_direct_modal_forces"


@dataclass(frozen=True)
class SimulationResult:
    """A sampled two-axis transverse sensor signal and auditable metadata."""

    acceleration: pd.DataFrame
    metadata: dict[str, Any]

    @property
    def transverse_rms_ms2(self) -> float:
        """Combined realised y/z RMS acceleration in m/s²."""
        signal_values = self.acceleration
        return float(np.sqrt(np.mean(
            signal_values["ay_ms2"].to_numpy() ** 2
            + signal_values["az_ms2"].to_numpy() ** 2
        )))


def output_filter_sos(case: SimulationCase) -> tuple[float, np.ndarray]:
    """Return the fixed anti-alias filter applied before output resampling."""
    internal_fs = 1.0 / case.numerics.integration_dt_s
    output_fs = case.numerics.output_sample_rate_hz
    if internal_fs <= 2.0 * output_fs:
        raise ValueError("Internal sample rate must exceed twice output sample rate")
    cutoff_hz = min(0.42 * output_fs, 0.45 * internal_fs)
    return internal_fs, signal.butter(6, cutoff_hz, fs=internal_fs, output="sos")


def _transverse_circumferential_csd_factor(
    omega_rad_s: float,
    mean_flow_velocity_m_s: float,
    diameter_m: float,
) -> float:
    """First circumferential Fourier component of wrapped Corcos coherence.

    Uniform pressure around the circumference cannot bend a circular pipe. This
    analytic integral extracts the first asymmetric component relevant to one
    transverse bending direction and avoids an arbitrary angular cell count.
    """
    if omega_rad_s <= 0.0:
        return 0.0
    radius_m = diameter_m / 2.0
    circumference_m = np.pi * diameter_m
    decay_per_m = (
        CORCOS_ALPHA_CIRCUMFERENTIAL * omega_rad_s / mean_flow_velocity_m_s
    )
    first_wavenumber = 2.0 * np.pi / circumference_m
    return float(
        2.0 * np.pi * radius_m * decay_per_m
        * np.tanh(decay_per_m * circumference_m / 2.0)
        / (decay_per_m**2 + first_wavenumber**2)
    )


def _axial_modal_csd_integral(
    mode_values: np.ndarray,
    axial_step_m: float,
    omega_rad_s: float,
    mean_flow_velocity_m_s: float,
) -> np.ndarray:
    """Project the axial Corcos CSD onto all retained bending modes.

    The axial double integral is evaluated as an FFT convolution on a midpoint
    quadrature grid.  The quadrature density is set by a resolved convective
    wavelength, not by an empirical pressure-field correlation length.
    """
    point_count = len(mode_values)
    offsets = np.arange(-(point_count - 1), point_count)
    separation_m = -offsets * axial_step_m
    decay_per_m = (
        CORCOS_ALPHA_STREAMWISE * omega_rad_s / mean_flow_velocity_m_s
    )
    convection_wavenumber = omega_rad_s / mean_flow_velocity_m_s
    kernel = np.exp(-decay_per_m * np.abs(separation_m)) * np.exp(
        1j * convection_wavenumber * separation_m
    )
    convolution = np.column_stack([
        signal.fftconvolve(mode_values[:, mode], kernel, mode="full")[
            point_count - 1:2 * point_count - 1
        ]
        for mode in range(mode_values.shape[1])
    ])
    value = axial_step_m**2 * (mode_values.T @ convolution)
    return (value + value.conj().T) / 2.0


def _modal_force_quadrature(
    case: SimulationCase, state: FlowState,
) -> tuple[np.ndarray, float]:
    """Choose convergence-controlled axial midpoint locations and spacing."""
    max_frequency_hz = case.numerics.output_sample_rate_hz / 2.0
    density = case.numerics.axial_points_per_shortest_convective_wavelength
    point_count = max(
        64,
        int(np.ceil(
            case.pipe.length_m * max_frequency_hz * density
            / state.mean_velocity_m_s
        )),
    )
    step_m = case.pipe.length_m / point_count
    return (np.arange(point_count) + 0.5) * step_m, step_m


def _stable_csd_factor(csd: np.ndarray) -> np.ndarray:
    """Return a PSD-preserving factor; clips only negative round-off noise."""
    eigenvalues, eigenvectors = np.linalg.eigh((csd + csd.conj().T) / 2.0)
    return eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))[None, :]


def _modal_force_realisation(
    case: SimulationCase,
    beam: BeamModel,
    state: FlowState,
    time_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | str]]:
    """Sample two transverse modal-force records from the cited pressure CSD."""
    require_applicable(state)
    time_s = np.asarray(time_s, dtype=float)
    if len(time_s) < 4 or not np.allclose(np.diff(time_s), time_s[1] - time_s[0]):
        raise ValueError("time_s must contain at least four equally spaced samples")

    internal_fs, anti_alias_sos = output_filter_sos(case)
    if not np.isclose(internal_fs, 1.0 / (time_s[1] - time_s[0])):
        raise ValueError("time_s spacing must equal integration_dt_s")

    count_time = len(time_s)
    frequencies_hz = np.fft.rfftfreq(count_time, case.numerics.integration_dt_s)
    point_psd_pa2_per_hz = lysak_point_pressure_psd(
        frequencies_hz, case.pipe, case.water, state,
    )
    frequency_step_hz = 1.0 / (count_time * case.numerics.integration_dt_s)
    # Exclude the zero-mean bin and even-N Nyquist bin (the latter cannot carry
    # a complex convective CSD while preserving real time-domain signals).
    last_complex_bin = len(frequencies_hz) - (1 if count_time % 2 == 0 else 0)
    selected = np.flatnonzero(
        (frequencies_hz > 0.0)
        & (frequencies_hz <= case.numerics.output_sample_rate_hz / 2.0)
        & (np.arange(len(frequencies_hz)) < last_complex_bin)
    )
    if len(selected) == 0:
        raise ValueError("No positive temporal frequency lies in the output band")

    positions_m, axial_step_m = _modal_force_quadrature(case, state)
    mode_values = mode_shapes_at_positions(
        case.pipe, case.numerics, beam, positions_m,
    )
    mode_count = len(beam.frequency_hz)
    force_y_spectrum = np.zeros((len(frequencies_hz), mode_count), dtype=complex)
    force_z_spectrum = np.zeros_like(force_y_spectrum)
    random = np.random.default_rng(case.numerics.seed)
    damping, stiffness = modal_dynamics_matrices(
        case.pipe, case.mechanics, beam, state.mean_velocity_m_s,
    )
    sensor_weights = sensor_mode_weights(
        case.pipe, case.mechanics, case.numerics, beam,
    )
    _, filter_response = signal.sosfreqz(
        anti_alias_sos, worN=frequencies_hz, fs=internal_fs,
    )
    expected_transverse_variance = 0.0

    for index in selected:
        omega_rad_s = 2.0 * np.pi * frequencies_hz[index]
        force_csd = point_psd_pa2_per_hz[index]
        force_csd *= _transverse_circumferential_csd_factor(
            omega_rad_s, state.mean_velocity_m_s, case.pipe.inner_diameter_m,
        )
        force_csd *= _axial_modal_csd_integral(
            mode_values, axial_step_m, omega_rad_s, state.mean_velocity_m_s,
        )
        factor = _stable_csd_factor(force_csd)
        for spectrum in (force_y_spectrum, force_z_spectrum):
            white = (
                random.standard_normal(mode_count)
                + 1j * random.standard_normal(mode_count)
            ) / np.sqrt(2.0)
            spectrum[index] = (
                count_time * np.sqrt(frequency_step_hz / 2.0) * (factor @ white)
            )

        dynamic_stiffness = (
            stiffness - omega_rad_s**2 * np.eye(mode_count)
            + 1j * omega_rad_s * damping
        )
        acceleration_transfer = -omega_rad_s**2 * linalg.solve(
            dynamic_stiffness.T, sensor_weights, check_finite=False,
        )
        one_axis_psd = float(np.real(
            acceleration_transfer @ force_csd @ acceleration_transfer.conj()
        ))
        expected_transverse_variance += (
            max(0.0, 2.0 * one_axis_psd) * frequency_step_hz
            * abs(filter_response[index])**4
        )

    metadata: dict[str, float | int | str] = {
        "method": MODEL_METHOD,
        "pressure_projection": (
            "Direct modal CSD projection; no sampled CFD pressure field or "
            "coarse axial/azimuthal pressure grid."
        ),
        "pressure_rms_output_band_from_psd_pa": float(np.sqrt(
            np.sum(point_psd_pa2_per_hz[selected] * frequency_step_hz)
        )),
        "modal_force_spatial_quadrature_points": int(len(positions_m)),
        "modal_force_spatial_points_per_convective_wavelength": int(
            case.numerics.axial_points_per_shortest_convective_wavelength
        ),
        "expected_transverse_rms_output_band_ms2": float(np.sqrt(
            expected_transverse_variance
        )),
    }
    return (
        np.fft.irfft(force_y_spectrum, n=count_time, axis=0),
        np.fft.irfft(force_z_spectrum, n=count_time, axis=0),
        metadata,
    )


def _filter_and_record(
    internal_values: np.ndarray,
    case: SimulationCase,
) -> np.ndarray:
    """Anti-alias and retain exactly the requested post-settling record."""
    internal_fs, anti_alias_sos = output_filter_sos(case)
    output_fs = case.numerics.output_sample_rate_hz
    # All production settings are much longer than filtfilt's pad requirement.
    # A causal fallback keeps deliberately short smoke tests usable.
    pad_length = 3 * (2 * len(anti_alias_sos) + 1)
    if len(internal_values) > pad_length:
        filtered = signal.sosfiltfilt(anti_alias_sos, internal_values)
    else:
        filtered = signal.sosfilt(anti_alias_sos, internal_values)
    stride = int(round(internal_fs / output_fs))
    settle_index = int(round(case.numerics.settling_s / case.numerics.integration_dt_s))
    output_count = int(round(case.numerics.duration_s * output_fs))
    index = settle_index + np.arange(output_count) * stride
    if len(index) == 0 or index[-1] >= len(filtered):
        raise ValueError("duration, settling time, and sample rates are inconsistent")
    return filtered[index]


def simulate_case(case: SimulationCase) -> SimulationResult:
    """Generate one conditional synthetic transverse-acceleration record.

    This function is intentionally strict: a flow outside the cited turbulent
    forcing model's applicability range raises ``PressureModelApplicabilityError``
    rather than returning an invented transition-flow signal.  The high-level
    dataset generator records those cases in its manifest as not simulated.
    """
    state = flow_state(case.flow_rate_lph, case.pipe, case.water)
    require_applicable(state)
    beam = build_beam_model(case.pipe, case.water, case.mechanics, case.numerics)

    total_steps = int(round(
        (case.numerics.duration_s + case.numerics.settling_s)
        / case.numerics.integration_dt_s
    ))
    time_s = np.arange(total_steps + 1) * case.numerics.integration_dt_s
    modal_y, modal_z, forcing_metadata = _modal_force_realisation(
        case, beam, state, time_s,
    )
    acceleration_y_modal = modal_acceleration(
        modal_y, case.numerics, case.pipe, case.mechanics, beam,
        state.mean_velocity_m_s,
    )
    acceleration_z_modal = modal_acceleration(
        modal_z, case.numerics, case.pipe, case.mechanics, beam,
        state.mean_velocity_m_s,
    )
    sensor_weights = sensor_mode_weights(
        case.pipe, case.mechanics, case.numerics, beam,
    )
    acceleration_y = _filter_and_record(acceleration_y_modal @ sensor_weights, case)
    acceleration_z = _filter_and_record(acceleration_z_modal @ sensor_weights, case)
    output_time_s = np.arange(len(acceleration_y)) / case.numerics.output_sample_rate_hz
    result = pd.DataFrame({
        "time_s": output_time_s,
        "ay_ms2": acceleration_y,
        "az_ms2": acceleration_z,
        "flow_rate_lph": np.full(len(output_time_s), case.flow_rate_lph),
        "case_name": np.full(len(output_time_s), case.name),
        "seed": np.full(len(output_time_s), case.numerics.seed, dtype=int),
    })
    realised_rms = float(np.sqrt(np.mean(acceleration_y**2 + acceleration_z**2)))
    metadata: dict[str, Any] = {
        "scientific_status": (
            "Conditional, physics-informed synthetic data; not a measurement, "
            "a CFD solution, or a validated design/safety prediction."
        ),
        "case": case.input_metadata(),
        "flow_state": state.metadata(),
        "forcing_model": published_model_metadata(),
        "structural_model": {
            "equation": (
                "M q_ddot + (C_s + U G) q_dot + (K_b - U^2 K_c) q = F(t)"
            ),
            "reference": (
                "Païdoussis, Fluid-Structure Interactions: Slender Structures "
                "and Axial Flow, Vol. 1, 2nd ed. (2014); Moulton et al. (2022), "
                "doi:10.1016/j.jfluidstructs.2022.103664"
            ),
            "discretisation": (
                "Euler-Bernoulli finite elements; average-acceleration Newmark "
                "time integration"
            ),
            "retained_mode_frequencies_hz": beam.frequency_hz.tolist(),
            "mass_per_length_kg_m": beam.mass_per_length_kg_m,
        },
        "output": {
            "trace_type": "two_axis_transverse_acceleration",
            "trace_dimension": 2,
            "simulated_components": ["ay_ms2", "az_ms2"],
            "coordinate_system": {
                "pipe_centreline_axis": "x (not modelled or written)",
                "transverse_axes": {
                    "y": "first transverse bending direction",
                    "z": "second, orthogonal transverse bending direction",
                },
            },
            "output_sample_rate_hz": case.numerics.output_sample_rate_hz,
            "recorded_duration_s": case.numerics.duration_s,
            "combined_transverse_realised_rms_ms2": realised_rms,
        },
        **forcing_metadata,
    }
    return SimulationResult(acceleration=result, metadata=metadata)
