"""Unit-explicit, immutable physical and numerical inputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal


SupportKind = Literal["clamped-clamped", "pinned-pinned"]


def _positive(name: str, value: float | int | str) -> float:
    """Coerce a YAML/CLI numeric value and give a clear units-safe error."""
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number; received {value!r}") from error
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number; received {value!r}")
    return number


def _nonnegative_finite(name: str, value: float | int | str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-negative number; received {value!r}") from error
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number; received {value!r}")
    return number


def _positive_int(name: str, value: int | float | str, *, minimum: int = 1) -> int:
    number = _positive(name, value)
    integer = int(number)
    if integer != number or integer < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}; received {value!r}")
    return integer


def _nonnegative_int(name: str, value: int | float | str) -> int:
    number = _nonnegative_finite(name, value)
    integer = int(number)
    if integer != number:
        raise ValueError(f"{name} must be an integer; received {value!r}")
    return integer


@dataclass(frozen=True)
class WaterProperties:
    """Declared liquid properties in SI units.

    The simulator intentionally does not infer viscosity from temperature. Use
    explicit values generated from an appropriate property source, or use the
    named 20 °C IAPWS reference convenience constructor.
    """

    density_kg_m3: float
    kinematic_viscosity_m2_s: float
    temperature_c: float | None = None
    pressure_pa: float | None = None
    source: str = "user supplied"
    label: str = "water"

    def __post_init__(self) -> None:
        object.__setattr__(self, "density_kg_m3", _positive("density_kg_m3", self.density_kg_m3))
        object.__setattr__(
            self,
            "kinematic_viscosity_m2_s",
            _positive("kinematic_viscosity_m2_s", self.kinematic_viscosity_m2_s),
        )
        if self.temperature_c is not None:
            try:
                temperature_c = float(self.temperature_c)
            except (TypeError, ValueError) as error:
                raise ValueError("temperature_c must be a finite number or null") from error
            if not math.isfinite(temperature_c):
                raise ValueError("temperature_c must be a finite number or null")
            object.__setattr__(self, "temperature_c", temperature_c)
        if self.pressure_pa is not None:
            object.__setattr__(self, "pressure_pa", _positive("pressure_pa", self.pressure_pa))

    @classmethod
    def freshwater_20c(cls) -> "WaterProperties":
        """Return liquid-water values at 20 °C and approximately 0.101325 MPa.

        rho=998.2 kg/m³ and nu=1.003e-6 m²/s are documented IAPWS-derived
        engineering values. For another thermodynamic state, supply both values
        explicitly rather than silently extrapolating this state.
        """
        return cls(
            density_kg_m3=998.2,
            kinematic_viscosity_m2_s=1.003e-6,
            temperature_c=20.0,
            pressure_pa=101_325.0,
            source="IAPWS 20 °C reference state",
            label="fresh water",
        )


@dataclass(frozen=True)
class PipeProperties:
    """Straight, circular pipe geometry and isotropic elastic material inputs."""

    length_m: float
    inner_diameter_m: float
    wall_thickness_m: float
    material_density_kg_m3: float
    youngs_modulus_pa: float
    material_label: str = "user supplied pipe material"

    def __post_init__(self) -> None:
        for name in (
            "length_m", "inner_diameter_m", "wall_thickness_m",
            "material_density_kg_m3", "youngs_modulus_pa",
        ):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))

    @property
    def outer_diameter_m(self) -> float:
        return self.inner_diameter_m + 2*self.wall_thickness_m


@dataclass(frozen=True)
class MechanicalProperties:
    """Idealised supports, damping, and sensor placement for one scenario."""

    support: SupportKind = "clamped-clamped"
    damping_ratio: float = 0.015
    sensor_x_m: float | None = None
    sensor_fraction_of_length: float | None = None

    def __post_init__(self) -> None:
        if self.support not in ("clamped-clamped", "pinned-pinned"):
            raise ValueError("support must be 'clamped-clamped' or 'pinned-pinned'")
        damping_ratio = _positive("damping_ratio", self.damping_ratio)
        object.__setattr__(self, "damping_ratio", damping_ratio)
        if damping_ratio >= 1:
            raise ValueError("damping_ratio must lie between 0 and 1")
        if self.sensor_x_m is not None:
            object.__setattr__(
                self, "sensor_x_m", _nonnegative_finite("sensor_x_m", self.sensor_x_m)
            )
        if self.sensor_fraction_of_length is not None:
            fraction = _nonnegative_finite(
                "sensor_fraction_of_length", self.sensor_fraction_of_length
            )
            if fraction > 1.0:
                raise ValueError("sensor_fraction_of_length must lie in [0, 1]")
            object.__setattr__(self, "sensor_fraction_of_length", fraction)
        if self.sensor_x_m is not None and self.sensor_fraction_of_length is not None:
            raise ValueError("Specify either sensor_x_m or sensor_fraction_of_length, not both")

    def sensor_position_m(self, pipe: PipeProperties) -> float:
        if self.sensor_x_m is not None:
            if self.sensor_x_m > pipe.length_m:
                raise ValueError("sensor_x_m must lie on the pipe")
            return self.sensor_x_m
        if self.sensor_fraction_of_length is None:
            # A centred sensor is a documented default, not a second input.
            return 0.5*pipe.length_m
        return self.sensor_fraction_of_length*pipe.length_m


@dataclass(frozen=True)
class NumericalControls:
    """Convergence and reproducibility controls; none is a physical calibrator."""

    duration_s: float = 12.0
    settling_s: float = 3.0
    integration_dt_s: float = 0.002
    output_sample_rate_hz: int = 100
    n_beam_elements: int = 28
    max_modal_frequency_hz: float = 160.0
    seed: int = 2026
    axial_points_per_shortest_convective_wavelength: int = 12

    def __post_init__(self) -> None:
        object.__setattr__(self, "duration_s", _positive("duration_s", self.duration_s))
        object.__setattr__(self, "settling_s", _nonnegative_finite("settling_s", self.settling_s))
        object.__setattr__(
            self, "integration_dt_s", _positive("integration_dt_s", self.integration_dt_s)
        )
        object.__setattr__(
            self, "output_sample_rate_hz", _positive_int("output_sample_rate_hz", self.output_sample_rate_hz)
        )
        object.__setattr__(
            self, "n_beam_elements", _positive_int("n_beam_elements", self.n_beam_elements, minimum=4)
        )
        object.__setattr__(
            self, "max_modal_frequency_hz", _positive("max_modal_frequency_hz", self.max_modal_frequency_hz)
        )
        object.__setattr__(
            self,
            "axial_points_per_shortest_convective_wavelength",
            _positive_int(
                "axial_points_per_shortest_convective_wavelength",
                self.axial_points_per_shortest_convective_wavelength,
                minimum=2,
            ),
        )
        object.__setattr__(self, "seed", _nonnegative_int("seed", self.seed))
        internal_sample_rate_hz = 1/self.integration_dt_s
        if internal_sample_rate_hz <= 2*self.output_sample_rate_hz:
            raise ValueError("integration_dt_s must give an internal rate above twice the output rate")
        ratio = internal_sample_rate_hz/self.output_sample_rate_hz
        if abs(ratio-round(ratio)) > 1e-9:
            raise ValueError("internal and output sample rates must have an integer ratio")
        for name, duration in (("duration_s", self.duration_s), ("settling_s", self.settling_s)):
            steps = duration / self.integration_dt_s
            if abs(steps - round(steps)) > 1e-9:
                raise ValueError(f"{name} must be an integer multiple of integration_dt_s")
        output_samples = self.duration_s * self.output_sample_rate_hz
        if abs(output_samples - round(output_samples)) > 1e-9:
            raise ValueError("duration_s must produce an integer number of output samples")


@dataclass(frozen=True)
class SimulationCase:
    """One fully specified flow/pipe/mechanical/numerical simulation case."""

    name: str
    flow_rate_lph: float
    water: WaterProperties
    pipe: PipeProperties
    mechanics: MechanicalProperties
    numerics: NumericalControls

    def __post_init__(self) -> None:
        object.__setattr__(self, "flow_rate_lph", _positive("flow_rate_lph", self.flow_rate_lph))
        if not self.name.strip():
            raise ValueError("name cannot be blank")

    def input_metadata(self) -> dict:
        return {
            "name": self.name,
            "flow_rate_lph": self.flow_rate_lph,
            "water": asdict(self.water),
            "pipe": asdict(self.pipe),
            "mechanics": asdict(self.mechanics),
            "numerics": asdict(self.numerics),
        }
