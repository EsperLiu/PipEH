"""Flow-state calculation and applicability guardrails."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import optimize

from .inputs import PipeProperties, WaterProperties


MIN_TURBULENT_BULK_REYNOLDS = 4_000.0
MIN_VALIDATED_FRICTION_REYNOLDS = 570.0


class PressureModelApplicabilityError(ValueError):
    """The cited turbulent wall-pressure forcing model cannot be applied."""


@dataclass(frozen=True)
class FlowState:
    """Derived hydraulic state for a requested flow rate."""

    flow_rate_lph: float
    mean_velocity_m_s: float
    bulk_reynolds_number: float
    friction_velocity_m_s: float
    friction_reynolds_number: float
    darcy_friction_factor: float
    applicable: bool
    applicability_message: str

    def metadata(self) -> dict:
        result = asdict(self)
        result["reynolds_number"] = result.pop("bulk_reynolds_number")
        return result


def flow_rate_to_velocity_m_s(flow_rate_lph: float, pipe: PipeProperties) -> float:
    area_m2 = np.pi*pipe.inner_diameter_m**2/4
    return flow_rate_lph/(3.6e6*area_m2)


def _solve_lysak_friction_velocity(
    mean_velocity_m_s: float,
    diameter_m: float,
    kinematic_viscosity_m2_s: float,
) -> float:
    """Solve Lysak (2006) Eq. 58 with its base-10 logarithm."""
    if mean_velocity_m_s <= 0:
        return 0.0

    def residual(friction_velocity_m_s: float) -> float:
        return (
            mean_velocity_m_s/friction_velocity_m_s
            - np.sqrt(8.0)*(
                2.0*np.log10(
                    np.sqrt(8.0)*friction_velocity_m_s*diameter_m
                    /kinematic_viscosity_m2_s
                ) - .8
            )
        )

    return float(optimize.brentq(
        residual, mean_velocity_m_s*1e-7, mean_velocity_m_s,
    ))


def flow_state(
    flow_rate_lph: float, pipe: PipeProperties, water: WaterProperties,
) -> FlowState:
    """Calculate Q → U, Re, u_tau, and model applicability."""
    velocity = flow_rate_to_velocity_m_s(flow_rate_lph, pipe)
    bulk_reynolds = velocity*pipe.inner_diameter_m/water.kinematic_viscosity_m2_s
    if bulk_reynolds < MIN_TURBULENT_BULK_REYNOLDS:
        return FlowState(
            flow_rate_lph, velocity, bulk_reynolds, np.nan, np.nan, np.nan, False,
            "Bulk Reynolds number is below 4,000; the fully developed turbulent "
            "wall-pressure model does not represent laminar or transition flow.",
        )
    friction_velocity = _solve_lysak_friction_velocity(
        velocity, pipe.inner_diameter_m, water.kinematic_viscosity_m2_s,
    )
    friction_reynolds = (
        friction_velocity*pipe.inner_diameter_m/water.kinematic_viscosity_m2_s
    )
    darcy_friction = 8*(friction_velocity/velocity)**2
    if friction_reynolds < MIN_VALIDATED_FRICTION_REYNOLDS:
        return FlowState(
            flow_rate_lph, velocity, bulk_reynolds, friction_velocity,
            friction_reynolds, darcy_friction, False,
            "Friction Reynolds number is below 570, the lowest pipe-flow comparison "
            "case reported by Lysak (2006).",
        )
    return FlowState(
        flow_rate_lph, velocity, bulk_reynolds, friction_velocity,
        friction_reynolds, darcy_friction, True,
        "Applicable to the idealised, fully developed turbulent-pipe scope.",
    )


def require_applicable(state: FlowState) -> None:
    if not state.applicable:
        raise PressureModelApplicabilityError(state.applicability_message)
