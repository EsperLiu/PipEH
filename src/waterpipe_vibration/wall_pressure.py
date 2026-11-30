"""Published turbulent wall-pressure ingredients used by the simulator.

The point spectrum follows P. D. Lysak, *Journal of Fluids Engineering*
128(2), 216--222 (2006), doi:10.1115/1.2170125, Eqs. (33), (37)--(58).
The spatial closure is the standard convective Corcos model.  Together they
define a *statistical* wall-pressure field; they do not solve CFD or invent a
pressure-RMS calibration coefficient.

The scope is deliberately narrow: straight, circular, hydraulically smooth,
fully developed, incompressible, single-phase turbulent pipe flow.  The
hydraulics module rejects requests outside that scope before this PSD is used.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate

from .hydraulics import FlowState, require_applicable
from .inputs import PipeProperties, WaterProperties


MODEL_IDENTIFIER = "Lysak2006_point_PSD + Corcos_convective_CSD"
LYSAK_REFERENCE = (
    "P. D. Lysak (2006), Modeling the Wall Pressure Spectrum in Turbulent "
    "Pipe Flows, Journal of Fluids Engineering 128(2), 216-222, "
    "doi:10.1115/1.2170125"
)
CORCOS_REFERENCE = (
    "G. M. Corcos (1964), The Structure of the Turbulent Pressure Field in "
    "Boundary-Layer Flows, Journal of Fluid Mechanics 18, 353-378; standard "
    "alpha_x=0.10, alpha_s=0.77 form also documented by Grasso, Roger & "
    "Moreau (2021), doi:10.1016/j.jsv.2020.115838"
)

# Lysak (2006), Eqs. (39), (49), and (54)--(56).  These published constants
# are intentionally not exposed as scenario calibration inputs.
VON_KARMAN_KAPPA = 0.40
VAN_DRIEST_DAMPING = 25.0
CORE_MIXING_KAPPA_0 = 0.14
C_MU = 0.09
ENERGY_WAVENUMBER_FACTOR = 1.9
ENERGY_WAVENUMBER_OVER_MIXING_LENGTH = ENERGY_WAVENUMBER_FACTOR * C_MU**0.75

# Standard convective Corcos-coherence parameters; not tuning knobs.
CORCOS_ALPHA_STREAMWISE = 0.10
CORCOS_ALPHA_CIRCUMFERENTIAL = 0.77

# Numerical integration controls.  They determine quadrature accuracy, not
# the physical pressure amplitude or correlation length.
PROFILE_GRID_POINTS = 1025
WALL_NORMAL_QUADRATURE_POINTS = 64
SPECTRAL_QUADRATURE_POINTS = 96


def published_model_metadata() -> dict[str, object]:
    """Return provenance written beside generated datasets.

    Keeping this separate from the user-declared water/pipe scenario makes the
    distinction between published model constants and hypothetical mechanical
    inputs auditable.
    """
    return {
        "identifier": MODEL_IDENTIFIER,
        "point_pressure_psd": {
            "reference": LYSAK_REFERENCE,
            "equations": "Lysak (2006), Eqs. 33 and 37-58",
            "published_constants": {
                "von_karman_kappa": VON_KARMAN_KAPPA,
                "van_driest_damping_kappa_w": VAN_DRIEST_DAMPING,
                "core_mixing_kappa_0": CORE_MIXING_KAPPA_0,
                "C_mu": C_MU,
                "energy_wavenumber_factor": ENERGY_WAVENUMBER_FACTOR,
            },
        },
        "spatial_coherence": {
            "reference": CORCOS_REFERENCE,
            "alpha_streamwise": CORCOS_ALPHA_STREAMWISE,
            "alpha_circumferential": CORCOS_ALPHA_CIRCUMFERENTIAL,
            "convection_velocity": "bulk velocity U (stated pipe-flow approximation)",
        },
        "numerical_quadrature": {
            "profile_grid_points": PROFILE_GRID_POINTS,
            "wall_normal_quadrature_points": WALL_NORMAL_QUADRATURE_POINTS,
            "spectral_quadrature_points": SPECTRAL_QUADRATURE_POINTS,
        },
    }


def _mixing_length_and_profile(
    diameter_m: float,
    kinematic_viscosity_m2_s: float,
    friction_velocity_m_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Lysak's mean-profile/turbulence quantities wall to centreline."""
    y = np.linspace(0.0, diameter_m / 2.0, PROFILE_GRID_POINTS)
    eta = 2.0 * y / diameter_m
    centre_distance = 1.0 - eta
    core_mixing_length = (
        CORE_MIXING_KAPPA_0
        * diameter_m
        / 2.0
        * (1.0 - 2.0 * centre_distance**2 + centre_distance**4)
        + VON_KARMAN_KAPPA
        * diameter_m
        / 4.0
        * centre_distance**2
        * (1.0 - centre_distance**2)
    )
    damping = 1.0 - np.exp(
        -friction_velocity_m_s * y
        / (VAN_DRIEST_DAMPING * kinematic_viscosity_m2_s)
    )
    mixing_length = core_mixing_length * damping

    # Stable form of Eq. (41), including its limiting wall value.
    mean_gradient = np.empty_like(y)
    positive = mixing_length > 0.0
    mean_gradient[positive] = 2.0 * friction_velocity_m_s**2 / (
        kinematic_viscosity_m2_s
        + np.sqrt(
            kinematic_viscosity_m2_s**2
            + 4.0 * mixing_length[positive] ** 2 * friction_velocity_m_s**2
        )
    )
    mean_gradient[~positive] = friction_velocity_m_s**2 / kinematic_viscosity_m2_s
    mean_velocity = integrate.cumulative_trapezoid(mean_gradient, y, initial=0.0)
    wall_normal_velocity_rms = mixing_length * mean_gradient  # Lysak Eq. (47)
    energy_wavenumber = np.zeros_like(y)
    energy_wavenumber[positive] = (
        ENERGY_WAVENUMBER_OVER_MIXING_LENGTH / mixing_length[positive]
    )
    return y, mean_velocity, mean_gradient, wall_normal_velocity_rms, energy_wavenumber


@lru_cache(maxsize=1)
def _legendre_nodes(count: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(count)


def _lysak_i_function(
    xi: np.ndarray,
    alpha: np.ndarray,
    spectral_nodes: np.ndarray,
    spectral_weights: np.ndarray,
) -> np.ndarray:
    """Numerically evaluate Lysak's Eq. (34) on an infinite spectral domain."""
    # tan maps the finite Gauss--Legendre interval to (-infinity, infinity).
    zeta = np.tan(0.5 * np.pi * spectral_nodes)
    jacobian = 0.5 * np.pi * (1.0 + zeta**2)
    radius = np.sqrt(xi[..., None] ** 2 + zeta[None, None, :] ** 2)
    denominator = (1.0 + xi[..., None] ** 2 + zeta[None, None, :] ** 2) ** (
        17.0 / 6.0
    )
    integrand = np.exp(-2.0 * alpha[None, :, None] * radius) / denominator
    return np.sum(integrand * (spectral_weights * jacobian)[None, None, :], axis=-1)


def lysak_point_pressure_psd(
    frequency_hz: np.ndarray,
    pipe: PipeProperties,
    water: WaterProperties,
    state: FlowState,
) -> np.ndarray:
    """Return one-sided point wall-pressure PSD, ``G_pp(f)`` [Pa²/Hz].

    This is Lysak (2006) Eq. (33), transformed to one-sided cyclic frequency
    by Eq. (57).  A zero-frequency entry denotes removed mean pressure and is
    returned as zero.  There is deliberately no fitted pressure multiplier.
    """
    frequency_hz = np.asarray(frequency_hz, dtype=float)
    if frequency_hz.ndim != 1 or np.any(~np.isfinite(frequency_hz)):
        raise ValueError("frequency_hz must be a finite one-dimensional array")
    if np.any(frequency_hz < 0.0):
        raise ValueError("frequency_hz cannot contain negative frequencies")
    require_applicable(state)

    nodes_y, weights_y = _legendre_nodes(WALL_NORMAL_QUADRATURE_POINTS)
    wall_distance_m = (nodes_y + 1.0) * pipe.inner_diameter_m / 4.0
    weights_y = weights_y * pipe.inner_diameter_m / 4.0
    profile = _mixing_length_and_profile(
        pipe.inner_diameter_m,
        water.kinematic_viscosity_m2_s,
        state.friction_velocity_m_s,
    )
    profile_y, profile_u, profile_gradient, profile_v, profile_ke = profile
    local_u = np.interp(wall_distance_m, profile_y, profile_u)
    local_gradient = np.interp(wall_distance_m, profile_y, profile_gradient)
    local_v = np.interp(wall_distance_m, profile_y, profile_v)
    local_ke = np.interp(wall_distance_m, profile_y, profile_ke)
    spectral_nodes, spectral_weights = _legendre_nodes(SPECTRAL_QUADRATURE_POINTS)

    phi = np.zeros_like(frequency_hz)
    positive_indices = np.flatnonzero(frequency_hz > 0.0)
    # Chunking controls only working memory and has no physical effect.
    for start in range(0, len(positive_indices), 64):
        selected = positive_indices[start : start + 64]
        omega = 2.0 * np.pi * frequency_hz[selected, None]
        xi = omega / (local_u[None, :] * local_ke[None, :])
        integral_i = _lysak_i_function(
            xi, local_ke * wall_distance_m, spectral_nodes, spectral_weights
        )
        integrand = (
            local_gradient[None, :] ** 2
            * local_v[None, :] ** 2
            * omega**2
            / (local_u[None, :] ** 3 * local_ke[None, :] ** 4)
            * integral_i
        )
        phi[selected] = 3.0 * water.density_kg_m3**2 * np.sum(
            integrand * weights_y[None, :], axis=1
        )

    # Eq. (57): G_pp(f) = 4 pi Phi_pp(2 pi f), one-sided PSD.
    return np.maximum(4.0 * np.pi * phi, 0.0)


def corcos_coherence(
    omega_rad_s: float,
    streamwise_separation_m: np.ndarray,
    circumferential_separation_m: np.ndarray,
    convection_velocity_m_s: float,
    circumference_m: float,
) -> np.ndarray:
    """Return the wrapped Corcos coherence for a closed pipe circumference.

    The exponential phase convects pressure structures downstream, while the
    two exponential envelopes represent their streamwise and circumferential
    loss of similarity.  This is a statistical closure, not a resolved CFD
    pressure field.
    """
    if omega_rad_s < 0.0 or convection_velocity_m_s <= 0.0 or circumference_m <= 0.0:
        raise ValueError("frequency, convection velocity, and circumference must be positive")
    streamwise_separation_m = np.asarray(streamwise_separation_m, dtype=float)
    circumferential_separation_m = np.asarray(circumferential_separation_m, dtype=float)
    decay_x = CORCOS_ALPHA_STREAMWISE * omega_rad_s / convection_velocity_m_s
    decay_s = CORCOS_ALPHA_CIRCUMFERENTIAL * omega_rad_s / convection_velocity_m_s
    streamwise = np.exp(-decay_x * np.abs(streamwise_separation_m)) * np.exp(
        1j * omega_rad_s * streamwise_separation_m / convection_velocity_m_s
    )
    arc = np.minimum(
        np.abs(circumferential_separation_m),
        circumference_m - np.abs(circumferential_separation_m),
    )
    wrapped_circumferential = (
        np.exp(-decay_s * arc) + np.exp(-decay_s * (circumference_m - arc))
    ) / (1.0 + np.exp(-decay_s * circumference_m))
    return streamwise * wrapped_circumferential
