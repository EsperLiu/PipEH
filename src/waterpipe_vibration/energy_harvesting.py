"""Linear inertial energy-harvester models driven by pipe acceleration traces.

The pipe simulator produces two orthogonal transverse accelerations at a
declared sensor point.  This module projects that motion onto a separately
declared harvester-sensitive axis and models the harvester as a base-excited
single-degree-of-freedom device.

``simulate_electromagnetic_harvester`` implements the coupled mechanical and
electrical equations for a linear electromagnetic transducer connected to a
resistive load.  ``simulate_mechanical_upper_bound`` deliberately reproduces
the simpler calculation in the project's earlier ``flow_to_power.ipynb``.  It
is retained only as an explicitly labelled mechanical upper bound, never as a
load-delivered electrical-power prediction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import trapezoid


_REQUIRED_TRACE_COLUMNS = ("time_s", "ay_ms2", "az_ms2")


def _positive(name: str, value: float | int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number; received {value!r}") from error
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number; received {value!r}")
    return number


def _nonnegative(name: str, value: float | int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-negative number; received {value!r}") from error
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number; received {value!r}")
    return number


def _finite(name: str, value: float | int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number; received {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; received {value!r}")
    return number


@dataclass(frozen=True)
class ElectromagneticHarvesterProperties:
    """Physical inputs for a linear electromagnetic inertial harvester.

    ``coupling_coefficient_v_s_m`` is both the voltage constant and force
    constant in SI units (V s/m = N/A) for a reciprocal electromagnetic
    transducer.  Values are device-specific inputs, normally measured or
    obtained from an electromagnetic finite-element model.  They are not
    fitted by this package.
    """

    proof_mass_kg: float
    resonant_frequency_hz: float
    mechanical_damping_ratio: float
    coil_inductance_h: float
    coil_resistance_ohm: float
    load_resistance_ohm: float
    coupling_coefficient_v_s_m: float
    travel_limit_m: float | None = None
    label: str = "user supplied electromagnetic harvester"
    source: str = "user supplied"

    def __post_init__(self) -> None:
        for name in (
            "proof_mass_kg",
            "resonant_frequency_hz",
            "coil_inductance_h",
            "coil_resistance_ohm",
            "load_resistance_ohm",
            "coupling_coefficient_v_s_m",
        ):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        damping_ratio = _nonnegative(
            "mechanical_damping_ratio", self.mechanical_damping_ratio,
        )
        object.__setattr__(self, "mechanical_damping_ratio", damping_ratio)
        if damping_ratio >= 1.0:
            raise ValueError("mechanical_damping_ratio must be below 1")
        if self.travel_limit_m is not None:
            object.__setattr__(
                self, "travel_limit_m", _positive("travel_limit_m", self.travel_limit_m),
            )
        if not self.label.strip():
            raise ValueError("label cannot be blank")
        if not self.source.strip():
            raise ValueError("source cannot be blank")

    @property
    def natural_angular_frequency_rad_s(self) -> float:
        return 2.0 * np.pi * self.resonant_frequency_hz

    @property
    def spring_stiffness_n_m(self) -> float:
        return self.proof_mass_kg * self.natural_angular_frequency_rad_s**2

    @property
    def mechanical_damping_n_s_m(self) -> float:
        return (
            2.0 * self.proof_mass_kg * self.mechanical_damping_ratio
            * self.natural_angular_frequency_rad_s
        )

    @property
    def total_resistance_ohm(self) -> float:
        return self.coil_resistance_ohm + self.load_resistance_ohm

    @property
    def coil_electrical_time_constant_s(self) -> float:
        return self.coil_inductance_h / self.total_resistance_ohm

    @property
    def low_frequency_electrical_damping_n_s_m(self) -> float:
        """Electrical damping under the low-inductance approximation.

        The coupled time-domain simulation below retains inductance.  This
        derived number is a helpful audit quantity, not a replacement model.
        """
        return self.coupling_coefficient_v_s_m**2 / self.total_resistance_ohm

    def input_metadata(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "derived": {
                "natural_angular_frequency_rad_s": self.natural_angular_frequency_rad_s,
                "spring_stiffness_n_m": self.spring_stiffness_n_m,
                "mechanical_damping_n_s_m": self.mechanical_damping_n_s_m,
                "total_resistance_ohm": self.total_resistance_ohm,
                "coil_electrical_time_constant_s": self.coil_electrical_time_constant_s,
                "low_frequency_electrical_damping_n_s_m": (
                    self.low_frequency_electrical_damping_n_s_m
                ),
            },
        }


@dataclass(frozen=True)
class MechanicalUpperBoundProperties:
    """Inputs for the legacy all-damping-is-harvestable upper-bound model.

    This class exists so a result from the previous project notebook remains
    reproducible without confusing it with electrical load power.  The total
    viscous damping is ``m * omega_n / Q`` and the model assumes that all of
    it can be converted with the declared efficiency.
    """

    proof_mass_kg: float
    resonant_frequency_hz: float
    quality_factor: float
    conversion_efficiency: float = 1.0
    travel_limit_m: float | None = None
    label: str = "legacy mechanical upper-bound harvester"
    source: str = "flow_to_power.ipynb illustrative assumptions"

    def __post_init__(self) -> None:
        for name in ("proof_mass_kg", "resonant_frequency_hz", "quality_factor"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        efficiency = _nonnegative("conversion_efficiency", self.conversion_efficiency)
        if efficiency > 1.0:
            raise ValueError("conversion_efficiency must lie in [0, 1]")
        object.__setattr__(self, "conversion_efficiency", efficiency)
        if self.travel_limit_m is not None:
            object.__setattr__(
                self, "travel_limit_m", _positive("travel_limit_m", self.travel_limit_m),
            )
        if not self.label.strip():
            raise ValueError("label cannot be blank")
        if not self.source.strip():
            raise ValueError("source cannot be blank")

    @property
    def natural_angular_frequency_rad_s(self) -> float:
        return 2.0 * np.pi * self.resonant_frequency_hz

    @property
    def spring_stiffness_n_m(self) -> float:
        return self.proof_mass_kg * self.natural_angular_frequency_rad_s**2

    @property
    def total_damping_n_s_m(self) -> float:
        return (
            self.proof_mass_kg * self.natural_angular_frequency_rad_s
            / self.quality_factor
        )

    def input_metadata(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "derived": {
                "natural_angular_frequency_rad_s": self.natural_angular_frequency_rad_s,
                "spring_stiffness_n_m": self.spring_stiffness_n_m,
                "total_damping_n_s_m": self.total_damping_n_s_m,
            },
        }


@dataclass(frozen=True)
class EnergyHarvestingResult:
    """One simulated harvester time history and its audit metadata."""

    trace: pd.DataFrame
    metadata: dict[str, Any]

    @property
    def energy_j(self) -> float:
        return float(self.metadata["result"]["energy_j"])

    @property
    def average_power_w(self) -> float:
        return float(self.metadata["result"]["average_power_w"])


def _prepare_base_acceleration(
    acceleration: pd.DataFrame,
    transverse_axis_angle_deg: float,
    resonant_frequency_hz: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | bool | str]]:
    """Validate a 2D trace and project it onto the harvester motion axis."""
    missing = [column for column in _REQUIRED_TRACE_COLUMNS if column not in acceleration]
    if missing:
        raise ValueError(
            "acceleration must contain the two-axis pipe trace columns "
            f"{list(_REQUIRED_TRACE_COLUMNS)}; missing {missing}"
        )
    if len(acceleration) < 4:
        raise ValueError("acceleration must contain at least four samples")
    values = acceleration.loc[:, _REQUIRED_TRACE_COLUMNS].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("acceleration time and components must be finite")
    time_s = values[:, 0]
    time_step_s = np.diff(time_s)
    if np.any(time_step_s <= 0.0):
        raise ValueError("time_s must be strictly increasing")
    nominal_dt_s = float(time_step_s[0])
    if not np.allclose(time_step_s, nominal_dt_s, rtol=1e-7, atol=1e-12):
        raise ValueError(
            "time_s must be uniformly sampled; resample the trace before "
            "simulating the harvester"
        )
    angle_deg = _finite("transverse_axis_angle_deg", transverse_axis_angle_deg)
    angle_rad = np.deg2rad(angle_deg)
    projected_ms2 = values[:, 1] * np.cos(angle_rad) + values[:, 2] * np.sin(angle_rad)
    removed_mean_ms2 = float(np.mean(projected_ms2))
    base_acceleration_ms2 = projected_ms2 - removed_mean_ms2
    sample_rate_hz = 1.0 / nominal_dt_s
    nyquist_frequency_hz = sample_rate_hz / 2.0
    if resonant_frequency_hz >= nyquist_frequency_hz:
        raise ValueError(
            "resonant_frequency_hz must be below the acceleration trace Nyquist "
            f"frequency ({nyquist_frequency_hz:.6g} Hz)"
        )
    return time_s, base_acceleration_ms2, {
        "transverse_axis_angle_deg": angle_deg,
        "axis_definition": "0 degrees = ay; +90 degrees = az",
        "removed_mean_base_acceleration_ms2": removed_mean_ms2,
        "input_sample_rate_hz": sample_rate_hz,
        "input_nyquist_frequency_hz": nyquist_frequency_hz,
        "resonance_within_0_4_sample_rate": bool(
            resonant_frequency_hz <= 0.4 * sample_rate_hz
        ),
    }


def _travel_metadata(
    relative_displacement_m: np.ndarray,
    travel_limit_m: float | None,
) -> dict[str, float | bool | str | None]:
    max_abs_displacement_m = float(np.max(np.abs(relative_displacement_m)))
    exceeded = (
        travel_limit_m is not None and max_abs_displacement_m > travel_limit_m
    )
    return {
        "travel_limit_m": travel_limit_m,
        "max_abs_relative_displacement_m": max_abs_displacement_m,
        "travel_limit_exceeded": exceeded,
        "travel_handling": (
            "No end-stop/contact nonlinearity is modelled. The linear trace is "
            "not rescaled or clipped; a travel exceedance makes the linear result "
            "unsuitable as a device-design prediction."
        ),
    }


def simulate_electromagnetic_harvester(
    acceleration: pd.DataFrame,
    harvester: ElectromagneticHarvesterProperties,
    *,
    transverse_axis_angle_deg: float = 0.0,
) -> EnergyHarvestingResult:
    """Simulate a coupled linear electromagnetic harvester on a pipe trace.

    The governing equations are

    ``m z_ddot + c_m z_dot + k z + K i = -m a_b(t)``
    ``L i_dot + (R_coil + R_load) i = K z_dot``

    where ``z`` is proof-mass motion relative to the pipe and ``a_b`` is the
    projected pipe acceleration.  The returned ``load_power_w`` is the power
    dissipated in the declared resistive load.  It excludes a rectifier,
    storage circuit, converter, and any later electronics losses.
    """
    time_s, base_acceleration_ms2, input_metadata = _prepare_base_acceleration(
        acceleration, transverse_axis_angle_deg, harvester.resonant_frequency_hz,
    )
    mass_kg = harvester.proof_mass_kg
    stiffness_n_m = harvester.spring_stiffness_n_m
    mechanical_damping_n_s_m = harvester.mechanical_damping_n_s_m
    coupling = harvester.coupling_coefficient_v_s_m
    inductance_h = harvester.coil_inductance_h
    resistance_ohm = harvester.total_resistance_ohm

    state_matrix = np.array([
        [0.0, 1.0, 0.0],
        [-stiffness_n_m / mass_kg, -mechanical_damping_n_s_m / mass_kg, -coupling / mass_kg],
        [0.0, coupling / inductance_h, -resistance_ohm / inductance_h],
    ])
    input_matrix = np.array([[0.0], [-1.0], [0.0]])
    output_matrix = np.eye(3)
    direct_matrix = np.zeros((3, 1))
    _, states, _ = signal.lsim(
        (state_matrix, input_matrix, output_matrix, direct_matrix),
        U=base_acceleration_ms2,
        T=time_s,
    )
    relative_displacement_m = states[:, 0]
    relative_velocity_ms = states[:, 1]
    coil_current_a = states[:, 2]
    load_voltage_v = coil_current_a * harvester.load_resistance_ohm
    load_power_w = harvester.load_resistance_ohm * coil_current_a**2
    coil_copper_loss_w = harvester.coil_resistance_ohm * coil_current_a**2
    mechanical_damping_loss_w = mechanical_damping_n_s_m * relative_velocity_ms**2
    duration_s = float(time_s[-1] - time_s[0])
    energy_j = float(trapezoid(load_power_w, time_s))
    travel = _travel_metadata(relative_displacement_m, harvester.travel_limit_m)
    trace = pd.DataFrame({
        "time_s": time_s,
        "base_acceleration_ms2": base_acceleration_ms2,
        "relative_displacement_m": relative_displacement_m,
        "relative_velocity_ms": relative_velocity_ms,
        "coil_current_a": coil_current_a,
        "load_voltage_v": load_voltage_v,
        "load_power_w": load_power_w,
        "coil_copper_loss_w": coil_copper_loss_w,
        "mechanical_damping_loss_w": mechanical_damping_loss_w,
    })
    metadata: dict[str, Any] = {
        "scientific_status": (
            "Conditional one-way simulation of a declared linear harvester driven "
            "by a conditional synthetic pipe-acceleration trace. Not a measurement "
            "or a validated installed-device power prediction."
        ),
        "model": {
            "name": "coupled linear electromagnetic base-excited inertial harvester",
            "equations": [
                "m z_ddot + c_m z_dot + k z + K i = -m a_b(t)",
                "L i_dot + (R_coil + R_load) i = K z_dot",
                "P_load(t) = R_load i(t)^2",
            ],
            "reference": (
                "Phan et al. (2021), Sensors 21(23), 7985, "
                "doi:10.3390/s21237985, Eqs. 1-9"
            ),
            "initial_conditions": "z = 0 m, z_dot = 0 m/s, i = 0 A",
            "one_way_coupling": (
                "The harvester is driven by the simulated pipe trace. Its added mass "
                "and reaction forces are not fed back into the pipe model."
            ),
        },
        "input_trace": input_metadata,
        "harvester": harvester.input_metadata(),
        "result": {
            "power_metric": "resistive load power before rectification and storage losses",
            "energy_j": energy_j,
            "average_power_w": energy_j / duration_s,
            "duration_s": duration_s,
            **travel,
        },
        "limitations": [
            "K, coil resistance, inductance, load resistance, mechanical damping, and travel are device-specific inputs; this package does not infer or calibrate them.",
            "The model uses a linear spring, damping, and coupling coefficient. It excludes end-stop impacts, magnetic nonlinearity, rectification, power-management electronics, storage, and attachment compliance.",
            "The pipe trace is sampled. A resonance near the input Nyquist frequency needs a higher-rate pipe simulation before interpreting power.",
        ],
    }
    return EnergyHarvestingResult(trace=trace, metadata=metadata)


def simulate_mechanical_upper_bound(
    acceleration: pd.DataFrame,
    harvester: MechanicalUpperBoundProperties,
    *,
    transverse_axis_angle_deg: float = 0.0,
) -> EnergyHarvestingResult:
    """Reproduce the earlier mass-damper-spring mechanical power upper bound.

    It treats total damping as fully harvestable, followed by the declared
    conversion efficiency.  It therefore provides a useful comparison bound,
    not an electromagnetic load-power model.
    """
    time_s, base_acceleration_ms2, input_metadata = _prepare_base_acceleration(
        acceleration, transverse_axis_angle_deg, harvester.resonant_frequency_hz,
    )
    mass_kg = harvester.proof_mass_kg
    damping_n_s_m = harvester.total_damping_n_s_m
    stiffness_n_m = harvester.spring_stiffness_n_m
    state_matrix = np.array([
        [0.0, 1.0],
        [-stiffness_n_m / mass_kg, -damping_n_s_m / mass_kg],
    ])
    input_matrix = np.array([[0.0], [-1.0]])
    _, states, _ = signal.lsim(
        (state_matrix, input_matrix, np.eye(2), np.zeros((2, 1))),
        U=base_acceleration_ms2,
        T=time_s,
    )
    relative_displacement_m = states[:, 0]
    relative_velocity_ms = states[:, 1]
    mechanical_upper_bound_power_w = (
        harvester.conversion_efficiency * damping_n_s_m * relative_velocity_ms**2
    )
    duration_s = float(time_s[-1] - time_s[0])
    energy_j = float(trapezoid(mechanical_upper_bound_power_w, time_s))
    travel = _travel_metadata(relative_displacement_m, harvester.travel_limit_m)
    trace = pd.DataFrame({
        "time_s": time_s,
        "base_acceleration_ms2": base_acceleration_ms2,
        "relative_displacement_m": relative_displacement_m,
        "relative_velocity_ms": relative_velocity_ms,
        "mechanical_upper_bound_power_w": mechanical_upper_bound_power_w,
    })
    metadata: dict[str, Any] = {
        "scientific_status": (
            "Conditional mechanical upper bound driven by a conditional synthetic "
            "pipe-acceleration trace. It is not a load-delivered electrical-power "
            "prediction."
        ),
        "model": {
            "name": "legacy base-excited mechanical upper-bound model",
            "equations": [
                "m z_ddot + b z_dot + k z = -m a_b(t)",
                "P_upper(t) = eta b z_dot(t)^2",
            ],
            "reference": "Project flow_to_power.ipynb, cells 7-10",
            "upper_bound_reason": (
                "The total damping b is treated as harvestable and the conversion "
                "efficiency is user-declared. It omits separate parasitic and "
                "electrical-load dynamics."
            ),
            "initial_conditions": "z = 0 m, z_dot = 0 m/s",
        },
        "input_trace": input_metadata,
        "harvester": harvester.input_metadata(),
        "result": {
            "power_metric": "mechanical harvestable-power upper bound",
            "energy_j": energy_j,
            "average_power_w": energy_j / duration_s,
            "duration_s": duration_s,
            **travel,
        },
        "limitations": [
            "All viscous damping is counted as harvestable. A real harvester has parasitic mechanical loss and electrical/load losses.",
            "No electromagnetic circuit, rectifier, converter, storage, or end-stop nonlinearity is modelled.",
            "The harvester does not feed added mass or reaction forces back into the pipe model.",
        ],
    }
    return EnergyHarvestingResult(trace=trace, metadata=metadata)
