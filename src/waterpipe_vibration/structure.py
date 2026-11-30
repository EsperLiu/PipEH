"""Linear structural model for a straight pipe conveying steady water flow.

The implementation is an Euler--Bernoulli beam finite-element model.  It
retains the standard contained-fluid transport terms used in reduced-order
pipe-conveying-fluid models: the Coriolis/gyroscopic term proportional to
mean flow velocity and the flow-induced geometric term proportional to its
square.  The model is intentionally linear and represents ideal end supports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .inputs import MechanicalProperties, NumericalControls, PipeProperties, WaterProperties


def _readonly(values: np.ndarray) -> np.ndarray:
    """Return an array which cannot be modified through the public model API."""
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class BeamModel:
    """Mass-normalized zero-flow bending modes and finite-element matrices.

    All matrices are in SI units.  ``shapes`` contains full finite-element
    displacement/rotation vectors whose columns satisfy ``phi.T @ M @ phi = I``.
    """

    stiffness: np.ndarray
    mass: np.ndarray
    flow_geometric: np.ndarray
    flow_coriolis: np.ndarray
    shapes: np.ndarray
    frequency_hz: np.ndarray
    all_frequency_hz: np.ndarray
    free_dofs: np.ndarray
    n_elements: int
    element_length_m: float
    bending_stiffness_nm2: float
    mass_per_length_kg_m: float
    pipe_mass_per_length_kg_m: float
    fluid_mass_per_length_kg_m: float

    @property
    def mode_count(self) -> int:
        """Number of retained bending modes."""
        return int(self.frequency_hz.size)

    @property
    def mode_shapes(self) -> np.ndarray:
        """Alias for the global degree-of-freedom by mode-shape matrix."""
        return self.shapes

    @property
    def K(self) -> np.ndarray:
        """Alias for the assembled elastic stiffness matrix."""
        return self.stiffness

    @property
    def M(self) -> np.ndarray:
        """Alias for the assembled pipe-plus-water mass matrix."""
        return self.mass


def build_beam_model(
    pipe: PipeProperties,
    water: WaterProperties,
    mechanics: MechanicalProperties,
    numerics: NumericalControls,
) -> BeamModel:
    """Assemble and reduce a straight water-filled pipe model.

    ``clamped-clamped`` fixes displacement and rotation at both ends;
    ``pinned-pinned`` fixes transverse displacement only.  The finite-element
    model uses two degrees of freedom (transverse displacement and slope) per
    node and retains all zero-flow modes below the requested frequency cutoff.
    """
    element_count = numerics.n_beam_elements
    dof_count = 2 * (element_count + 1)
    length = pipe.length_m
    element_length = length / element_count
    inner_diameter = pipe.inner_diameter_m
    outer_diameter = pipe.outer_diameter_m

    pipe_area = np.pi * (outer_diameter**2 - inner_diameter**2) / 4.0
    fluid_area = np.pi * inner_diameter**2 / 4.0
    second_moment = np.pi * (outer_diameter**4 - inner_diameter**4) / 64.0
    pipe_mass_per_length = pipe_area * pipe.material_density_kg_m3
    fluid_mass_per_length = fluid_area * water.density_kg_m3
    mass_per_length = pipe_mass_per_length + fluid_mass_per_length
    bending_stiffness = pipe.youngs_modulus_pa * second_moment

    # Consistent Euler--Bernoulli stiffness and mass matrices.
    le = element_length
    element_stiffness = bending_stiffness / le**3 * np.array(
        [
            [12.0, 6.0 * le, -12.0, 6.0 * le],
            [6.0 * le, 4.0 * le**2, -6.0 * le, 2.0 * le**2],
            [-12.0, -6.0 * le, 12.0, -6.0 * le],
            [6.0 * le, 2.0 * le**2, -6.0 * le, 4.0 * le**2],
        ]
    )
    element_mass = mass_per_length * le / 420.0 * np.array(
        [
            [156.0, 22.0 * le, 54.0, -13.0 * le],
            [22.0 * le, 4.0 * le**2, 13.0 * le, -3.0 * le**2],
            [54.0, 13.0 * le, 156.0, -22.0 * le],
            [-13.0 * le, -3.0 * le**2, -22.0 * le, 4.0 * le**2],
        ]
    )

    # Integral(Bg.T @ Bg) for the U^2 flow-induced geometric term.  In the
    # governing equation it appears as -m_f U^2 K_g.
    element_geometric = 1.0 / (30.0 * le) * np.array(
        [
            [36.0, 3.0 * le, -36.0, 3.0 * le],
            [3.0 * le, 4.0 * le**2, -3.0 * le, -le**2],
            [-36.0, -3.0 * le, 36.0, -3.0 * le],
            [3.0 * le, -le**2, -3.0 * le, 4.0 * le**2],
        ]
    )

    # 2 m_f integral(N_i dN_j/dx) for the Coriolis/gyroscopic term.  Gaussian
    # integration avoids treating this term as a numerical calibration value.
    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(4)
    reduced_points = 0.5 * (gauss_points + 1.0)
    reduced_weights = 0.5 * gauss_weights
    element_coriolis = np.zeros((4, 4))
    for coordinate, weight in zip(reduced_points, reduced_weights):
        r = coordinate
        shape = np.array(
            [
                1.0 - 3.0 * r**2 + 2.0 * r**3,
                le * (r - 2.0 * r**2 + r**3),
                3.0 * r**2 - 2.0 * r**3,
                le * (-r**2 + r**3),
            ]
        )
        derivative = np.array(
            [
                (-6.0 * r + 6.0 * r**2) / le,
                1.0 - 4.0 * r + 3.0 * r**2,
                (6.0 * r - 6.0 * r**2) / le,
                -2.0 * r + 3.0 * r**2,
            ]
        )
        element_coriolis += (
            2.0 * fluid_mass_per_length * weight * le * np.outer(shape, derivative)
        )

    stiffness = np.zeros((dof_count, dof_count))
    mass = np.zeros_like(stiffness)
    flow_geometric = np.zeros_like(stiffness)
    flow_coriolis = np.zeros_like(stiffness)
    for element in range(element_count):
        indices = np.array([2 * element, 2 * element + 1, 2 * element + 2, 2 * element + 3])
        stiffness[np.ix_(indices, indices)] += element_stiffness
        mass[np.ix_(indices, indices)] += element_mass
        flow_geometric[np.ix_(indices, indices)] += fluid_mass_per_length * element_geometric
        flow_coriolis[np.ix_(indices, indices)] += element_coriolis

    fixed = [0, 2 * element_count]
    if mechanics.support == "clamped-clamped":
        fixed.extend([1, 2 * element_count + 1])
    free = np.array([index for index in range(dof_count) if index not in fixed], dtype=int)
    eigenvalues, reduced_modes = linalg.eigh(
        stiffness[np.ix_(free, free)], mass[np.ix_(free, free)], check_finite=False
    )
    all_frequency_hz = np.sqrt(np.maximum(eigenvalues, 0.0)) / (2.0 * np.pi)
    retained = np.where(
        (all_frequency_hz > 1.0e-6)
        & (all_frequency_hz <= numerics.max_modal_frequency_hz)
    )[0]
    if retained.size == 0:
        raise ValueError(
            "No bending modes fall below max_modal_frequency_hz; increase the cutoff."
        )
    shapes = np.zeros((dof_count, retained.size))
    shapes[free, :] = reduced_modes[:, retained]

    return BeamModel(
        stiffness=_readonly(stiffness),
        mass=_readonly(mass),
        flow_geometric=_readonly(flow_geometric),
        flow_coriolis=_readonly(flow_coriolis),
        shapes=_readonly(shapes),
        frequency_hz=_readonly(all_frequency_hz[retained]),
        all_frequency_hz=_readonly(all_frequency_hz),
        free_dofs=_readonly(free),
        n_elements=element_count,
        element_length_m=element_length,
        bending_stiffness_nm2=bending_stiffness,
        mass_per_length_kg_m=mass_per_length,
        pipe_mass_per_length_kg_m=pipe_mass_per_length,
        fluid_mass_per_length_kg_m=fluid_mass_per_length,
    )


def mode_shapes_at_positions(
    pipe: PipeProperties,
    numerics: NumericalControls,
    beam: BeamModel,
    positions_m: np.ndarray,
) -> np.ndarray:
    """Evaluate retained mass-normalized displacement modes at axial positions."""
    positions = np.asarray(positions_m, dtype=float)
    if positions.ndim != 1 or np.any(positions < 0.0) or np.any(positions > pipe.length_m):
        raise ValueError("positions_m must be a one-dimensional list of points on the pipe")
    element_count = numerics.n_beam_elements
    le = beam.element_length_m
    elements = np.minimum((positions / le).astype(int), element_count - 1)
    local = np.clip((positions - elements * le) / le, 0.0, 1.0)
    values = np.empty((positions.size, beam.mode_count))
    for element in np.unique(elements):
        selected = elements == element
        r = local[selected]
        shape_functions = np.column_stack(
            (
                1.0 - 3.0 * r**2 + 2.0 * r**3,
                le * (r - 2.0 * r**2 + r**3),
                3.0 * r**2 - 2.0 * r**3,
                le * (-r**2 + r**3),
            )
        )
        indices = np.array([2 * element, 2 * element + 1, 2 * element + 2, 2 * element + 3])
        values[selected] = shape_functions @ beam.shapes[indices, :]
    return values


def sensor_mode_weights(
    pipe: PipeProperties,
    mechanics: MechanicalProperties,
    numerics: NumericalControls,
    beam: BeamModel,
) -> np.ndarray:
    """Return modal displacement weights at the declared sensor position."""
    position = mechanics.sensor_position_m(pipe)
    return mode_shapes_at_positions(pipe, numerics, beam, np.array([position]))[0]


def modal_dynamics_matrices(
    pipe: PipeProperties,
    mechanics: MechanicalProperties,
    beam: BeamModel,
    mean_flow_velocity_m_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the modal damping and stiffness matrices at a steady flow speed.

    With mass-normalized zero-flow modes, the retained equation is
    ``qdd + (C_s + U G) qd + (K_b - U² K_c) q = F``.
    Structural damping is a declared scenario input; transport matrices are
    derived from water mass and mean velocity.
    """
    if mean_flow_velocity_m_s < 0.0:
        raise ValueError("mean_flow_velocity_m_s cannot be negative")
    angular_frequency = 2.0 * np.pi * beam.frequency_hz
    structural_damping = np.diag(2.0 * mechanics.damping_ratio * angular_frequency)
    mode_shapes = beam.shapes
    coriolis = mode_shapes.T @ beam.flow_coriolis @ mode_shapes
    geometric = mode_shapes.T @ beam.flow_geometric @ mode_shapes
    damping = structural_damping + mean_flow_velocity_m_s * coriolis
    stiffness = np.diag(angular_frequency**2) - mean_flow_velocity_m_s**2 * geometric
    return damping, stiffness


def modal_acceleration(
    forces: np.ndarray,
    numerics: NumericalControls,
    pipe: PipeProperties,
    mechanics: MechanicalProperties,
    beam: BeamModel,
    mean_flow_velocity_m_s: float,
) -> np.ndarray:
    """Integrate modal acceleration with average-acceleration Newmark method.

    ``forces`` must be a time-by-mode array of generalized force.  The solver
    handles the coupled, non-symmetric Coriolis damping matrix rather than
    replacing it with independent single-degree-of-freedom oscillators.
    """
    force_history = np.asarray(forces, dtype=float)
    if force_history.ndim != 2 or force_history.shape[1] != beam.mode_count:
        raise ValueError("forces must have shape (time, retained_mode_count)")
    if force_history.shape[0] < 1:
        raise ValueError("forces must contain at least one time step")

    damping, stiffness = modal_dynamics_matrices(
        pipe, mechanics, beam, mean_flow_velocity_m_s
    )
    timestep = numerics.integration_dt_s
    beta, gamma = 0.25, 0.5
    a0 = 1.0 / (beta * timestep**2)
    a1 = gamma / (beta * timestep)
    a2 = 1.0 / (beta * timestep)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = timestep * (gamma / (2.0 * beta) - 1.0)
    effective_stiffness = stiffness + a0 * np.eye(beam.mode_count) + a1 * damping
    lu_factor = linalg.lu_factor(effective_stiffness, check_finite=False)

    displacement = np.zeros(beam.mode_count)
    velocity = np.zeros(beam.mode_count)
    acceleration = force_history[0] - damping @ velocity - stiffness @ displacement
    output = np.zeros_like(force_history)
    output[0] = acceleration
    for index in range(1, force_history.shape[0]):
        rhs = (
            force_history[index]
            + a0 * displacement
            + a2 * velocity
            + a3 * acceleration
            + damping @ (a1 * displacement + a4 * velocity + a5 * acceleration)
        )
        next_displacement = linalg.lu_solve(lu_factor, rhs, check_finite=False)
        next_acceleration = (
            a0 * (next_displacement - displacement) - a2 * velocity - a3 * acceleration
        )
        next_velocity = velocity + timestep * (
            (1.0 - gamma) * acceleration + gamma * next_acceleration
        )
        displacement, velocity, acceleration = (
            next_displacement,
            next_velocity,
            next_acceleration,
        )
        output[index] = acceleration
    return output
