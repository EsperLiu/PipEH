# Water-pipe vibration model

waterpipe_vibration is a Python package for generating conditional, physics-informed synthetic transverse-acceleration datasets for a straight, water-filled pipe. It turns explicit water, pipe, support, damping, sensor, and flow inputs into reproducible acceleration time histories and an audit trail of the assumptions used.

> **Scientific status:** this is a published-model-based reduced-order simulator. It is neither CFD, a measurement, nor a validated design or safety prediction for an unknown installation.

The implementation deliberately avoids an arbitrary pressure-amplitude scale, arbitrary pressure correlation length, transition-flow interpolation, or fitted background-vibration floor. Turbulent forcing uses cited Lysak and Corcos models; pipe mechanics remain declared scenario inputs.

## Install

Use Python 3.10 or later.

~~~bash
cd /path/to/waterpipe_vibration_model
python -m pip install -e '.[dev]'
~~~

### Open the energy-harvesting notebook

Run these commands from the repository root (Python 3.10 or later):

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,notebook]'
python -m ipykernel install --user --name waterpipe-vibration --display-name "Water-pipe vibration"
jupyter lab notebooks/expanded_pipe_energy_harvesting.ipynb
~~~

Select the **Water-pipe vibration** kernel. On Windows, activate the environment
with `.venv\Scripts\activate` instead. The notebook uses the local package,
example YAML plans, and bundled results; keep this repository together.
Its final example cell can generate a longer stationary acceleration record
when explicitly enabled. Longer records require more processing time and memory.

The GitHub upload package includes the 36 expanded acceleration traces and
their energy-harvesting results so the notebook's input paths work immediately.
Older exploratory runs, environments, caches, and notebook checkpoints are
excluded. New simulation directories are ignored by Git by default; deliberately
select any additional data before sharing it. Saved notebook outputs may show
the original machine's project path; the runnable cells discover the checkout
location dynamically.

Run the package checks with `python -m pytest`. To regenerate the bundled
examples, use the dataset and energy-harvesting commands below with new, empty
output directories; the tools protect existing runs from overwriting.

No software license has been selected for this project. Before making the
repository public, its owner should choose a license that states permitted reuse.

## Quick start

Run the supplied multi-condition example:

~~~bash
python generate_dataset.py \
  --config examples/dataset.yaml \
  --output datasets/example_run
~~~

The installed command is equivalent:

~~~bash
waterpipe-vibration \
  --config examples/dataset.yaml \
  --output datasets/example_run
~~~

For the three controlled, representative water-pipe scenarios used in the
project discussion, run:

~~~bash
python generate_dataset.py \
  --config examples/three_representative_water_pipes.yaml \
  --output outputs/three_representative_water_pipes
~~~

All three use ideal clamped ends, a midspan sensor, and the same declared
1.5% damping ratio. This is a geometry comparison, not a reconstruction of
the supports on a specific industrial installation.

### Expanded representative straight-pipe library

`examples/expanded_representative_water_pipes.yaml` broadens the controlled
library to **nine** straight, exposed, water-filled pipe spans and **36**
flow conditions. Generate its independent, two-axis traces with:

~~~bash
python generate_dataset.py \
  --config examples/expanded_representative_water_pipes.yaml \
  --output outputs/expanded_representative_water_pipes_2d \
  --no-plots
~~~

| ID | Pipe / tube geometry | Analytical span and ideal end condition | Flow conditions (L/h) |
|---|---|---|---|
| S1 | NPS 1 Sch. 40S 316L | 2.8 m, clamped--clamped | 1,000; 2,000; 3,000; 5,000 |
| M1 | NPS 2 Sch. 40 carbon steel | 4.0 m, clamped--clamped | 2,000; 4,000; 8,000; 12,000 |
| L1 | NPS 4 Sch. 40 carbon steel | 6.0 m, clamped--clamped | 5,000; 10,000; 15,000; 20,000 |
| C1 | 1 in Type L Cu-DHP copper tube | 1.83 m, pinned--pinned | 1,000; 2,000; 3,000; 5,000 |
| H1 | 1.5 in OD × 16 ga ASTM A270 316L sanitary tube | 2.44 m, pinned--pinned | 1,500; 3,000; 5,000; 7,000 |
| SS2 | NPS 2 Sch. 10S 316L | 4.0 m, clamped--clamped | 3,000; 6,000; 10,000; 14,000 |
| P1 | NPS 3 Sch. 40 carbon steel | 3.7 m, pinned--pinned | 5,000; 10,000; 15,000; 20,000 |
| W1 | NPS 6 Sch. 40 carbon steel | 5.2 m, pinned--pinned | 15,000; 30,000; 45,000; 60,000 |
| W2 | NPS 8 Sch. 40 carbon steel | 5.8 m, pinned--pinned | 30,000; 60,000; 90,000; 120,000 |

The nominal copper dimensions come from the Copper Development Association's
Type L table; steel and stainless nominal pipe dimensions follow ASME B36.10
and B36.19, respectively.  The sanitary-tube geometry is the common 1.5 in
OD × 0.065 in (16 gauge) A270 configuration.  The C1 length is a deliberately
conservative 6 ft analytical building-services span (not a universal code
requirement); H1 follows Dixon's 8 ft maximum
hanger-spacing guidance for 1--1.5 in tube; and the P1/W1/W2 lengths use
ASME B31.1 water-service suggested maximum support spacings of 12, 17, and
19 ft, respectively.

Those references inform **geometry and span selection only**. A support-span
table controls sustained sag/stress in a given installation; it does not
identify vibration boundary stiffness. `pinned-pinned` and `clamped-clamped`
remain explicit beam-model idealisations. S1, M1, L1, and SS2 are retained
controlled rigid-spool comparisons rather than code-compliant installation
drawings. In particular, the B31.1 water-service table is based on a
fixed-beam support assumption and excludes concentrated loads; a simply
supported vibration span at the same length is a different structural model.

The library intentionally excludes polymer pipes, flexible hoses, buried
mains, fittings-rich assemblies, pumps/valves, and pressure-pulsation cases.
Their viscoelasticity, soil interaction, joints, acoustics, or local flow
separation require physics that this straight-pipe model does not contain.

If a long run is interrupted, rerun the exact same plan with `--resume`.
The generator verifies the stored plan metadata, preserves complete signal and
metadata pairs, and writes only missing cases before rebuilding the manifest
and figure.

Or simulate one declared case from Python:

~~~python
from waterpipe_vibration import (
    MechanicalProperties,
    NumericalControls,
    PipeProperties,
    SimulationCase,
    WaterProperties,
    simulate_case,
)

water = WaterProperties.freshwater_20c()
pipe = PipeProperties(
    length_m=2.8,
    inner_diameter_m=0.025,
    wall_thickness_m=0.002,
    material_density_kg_m3=8000.0,
    youngs_modulus_pa=193e9,
    material_label="illustrative stainless steel",
)
mechanics = MechanicalProperties(
    support="clamped-clamped",
    damping_ratio=0.015,
    sensor_fraction_of_length=0.5,
)
numerics = NumericalControls(duration_s=12.0, settling_s=3.0, seed=2026)

result = simulate_case(
    SimulationCase(
        name="baseline_2000_Lph",
        flow_rate_lph=2000.0,
        water=water,
        pipe=pipe,
        mechanics=mechanics,
        numerics=numerics,
    )
)
# The physical result is a two-axis transverse trace: y and z only.
trace_2d = result.acceleration[["time_s", "ay_ms2", "az_ms2"]]
trace_2d.to_csv("baseline_2000_Lph.csv", index=False)
print(result.metadata["output"]["combined_transverse_realised_rms_ms2"])
~~~

The model rejects a flow outside its stated turbulent-pipe applicability range. It does not silently emit a zero signal or invent a laminar-flow forcing law.

## Inputs: three deliberately separate categories

All inputs use SI units and immutable Python data objects. The configuration keeps physical assumptions, published model constants, and numerical controls separate so that a synthetic result remains auditable.

### Physical scenario inputs

| Object | Important fields | Meaning |
|---|---|---|
| WaterProperties | density, kinematic viscosity, temperature/pressure labels | Liquid state used for flow quantities. Temperature never silently guesses viscosity. |
| PipeProperties | length, inner diameter, wall thickness, material density, Young's modulus | Geometry and linear elastic material properties. |
| MechanicalProperties | idealised support, damping ratio, sensor location | Mounting and measurement assumptions that can strongly affect response. |
| SimulationCase | flow rate and the objects above | One complete flow / structure / numerical scenario. |

WaterProperties.freshwater_20c() is a named reference state: 998.2 kg/m³ and 1.003e-6 m²/s at roughly 20 °C and 0.101325 MPa. For another water state, supply both density and kinematic viscosity explicitly and record their source.

### Published forcing-model constants

These values are retained in code rather than offered as calibration knobs:

| Constant | Value | Role |
|---|---:|---|
| von Kármán constant, κ | 0.40 | Lysak mean-flow / mixing-length closure |
| van Driest damping parameter | 25 | Lysak near-wall damping |
| core mixing constant | 0.14 | Lysak mixing-length expression |
| Cμ | 0.09 | Lysak turbulence closure |
| energy-wavenumber factor | 1.9 | Lysak spectral closure |
| Corcos streamwise decay, αx | 0.10 | Streamwise pressure coherence |
| Corcos circumferential decay, αs | 0.77 | Circumferential pressure coherence |

They are empirical components of cited literature, not values fitted to a target vibration dataset by this package. Every run records them in its metadata.

### Numerical controls

NumericalControls contains duration, settling time, integration time step, output sample rate, finite-element count, retained modal band, random seed, and axial quadrature resolution. These are convergence and reproducibility controls, not mechanical or turbulence fitting parameters.

The seed changes one statistically valid time-history realization. It should not be selected because it happens to match a desired measured RMS.

## Theory: from flow rate to vibration

The model is a chain of engineering approximations, not a CFD solver.

### 1. Flow rate becomes a turbulent flow state

For pipe inner diameter \(D\), volumetric flow rate \(Q\), and water kinematic viscosity \(\nu\), the package computes

\[
U = \frac{4Q}{\pi D^2}, \qquad Re = \frac{UD}{\nu}.
\]

U is mean (bulk) pipe velocity. Re, the Reynolds number, compares inertia with viscosity. At very low Re, layers follow orderly paths (laminar flow). At high Re, velocity and pressure contain broadband turbulent fluctuations. The forcing model here is only for the latter situation.

Friction velocity \(u_\tau\) is found from Lysak's published smooth-pipe relation (Eq. 58). It gives a wall-shear scale, with corresponding friction Reynolds number

\[
Re_\tau = \frac{u_\tau D}{\nu}.
\]

The package records—not simulates—cases with \(Re < 4{,}000\), and also rejects \(Re_\tau < 570\), the lower boundary of Lysak's pipe-flow comparisons. Those are scope guardrails, not a guarantee that every flow above them is fully characterized.

### 2. A cited statistical wall-pressure spectrum

Turbulence makes wall pressure fluctuate. Instead of inventing a random amplitude, the package evaluates the one-sided point wall-pressure power spectral density (PSD), \(G_{pp}(f)\), from Lysak (2006), Eqs. 33 and 37–58. A PSD describes how variance is distributed over frequency; integrating it over a frequency band gives pressure variance.

Lysak's model evaluates a smooth, fully developed turbulent-pipe profile and spectral closure from declared water properties, pipe diameter, bulk speed, and the fixed published constants above. It does **not** solve instantaneous Navier–Stokes equations or reconstruct the actual pressure map in one specific pipe.

### 3. A cited model of pressure coherence

A point PSD does not say whether pressure at two positions pushes the pipe in the same direction. The Corcos convective coherence closure supplies that relationship:

\[
\Gamma(\Delta x,\Delta s,\omega) =
e^{-\alpha_x\omega |\Delta x|/U}
e^{i\omega\Delta x/U}
e^{-\alpha_s\omega |\Delta s|/U}.
\]

In plain language:

- The complex phase factor represents turbulent structures travelling downstream.
- The axial decay says two positions become less similar with separation.
- The circumferential decay says the same around the pipe wall.

The circumferential term is wrapped periodically because the wall is a closed circle. The bulk velocity is used as a convection-speed approximation. This is a documented closure, not a pipe-specific measurement or CFD pressure field.

### 4. Direct pressure-to-mode projection

Only pressure that is uneven around the circumference can bend a round pipe. Uniform pressure expands or compresses it symmetrically and cancels in a transverse-force balance.

For bending mode \(\phi_m(x)\), a transverse modal force has the form

\[
F_{m,y}(t) = \int_0^L \phi_m(x)R
  \int_0^{2\pi}p(x,\theta,t)\cos\theta\,d\theta\,dx.
\]

The implementation combines the Lysak PSD and Corcos coherence into a cross-spectral density (CSD), then projects that CSD directly into structural modal forces:

\[
S_{pp}(f) \longrightarrow S_{F_mF_n}(f).
\]

It therefore does **not** sum a coarse grid of assumed pressure pixels. An analytic first circumferential component and convergence-controlled axial quadrature prevent angular cell count or grid spacing from becoming a hidden forcing calibration. The result is still a statistical forcing model: it is related to flow by published relationships, but it is not the true instantaneous pressure field in a particular pipe.

### 5. Pipe response

The pipe is represented as an Euler–Bernoulli beam carrying steady internal fluid. The retained modal equation is

\[
M\ddot q + (C_s + UG)\dot q + (K_b - U^2K_c)q = F(t).
\]

\(M\) includes pipe and contained-water inertia, \(C_s\) contains declared structural damping, and \(K_b\) is bending stiffness. The \(UG\) and \(U^2K_c\) terms are the standard steady internal-flow transport terms. Finite elements obtain the modes, and average-acceleration Newmark integration solves response.

The model filters and downsamples a **two-axis transverse acceleration trace**.
It writes `ay_ms2` and `az_ms2`, the two orthogonal bending directions normal
to the pipe centreline. It deliberately does not model or write an axial
(`x`) acceleration component.

## Dataset configuration

The YAML file has common defaults and one or more scenarios. A scenario overrides only values that differ, then provides its flow rates and **base seeds**. The default `independent_case` strategy deterministically derives a different random-realisation seed for every resolved configuration/flow/base-seed combination. See [examples/dataset.yaml](examples/dataset.yaml).

~~~yaml
defaults:
  water:
    density_kg_m3: 998.2
    kinematic_viscosity_m2_s: 1.003e-6
  pipe:
    length_m: 2.8
    inner_diameter_m: 0.025
    wall_thickness_m: 0.002
    material_density_kg_m3: 8000.0
    youngs_modulus_pa: 193e9
  mechanics:
    support: clamped-clamped
    damping_ratio: 0.015
    sensor_fraction_of_length: 0.5

seed_strategy: independent_case

scenarios:
  - name: baseline
    flow_rates_lph: [1000.0, 2000.0]
    seeds: [2026]
~~~

Use the high-level loader and generator from Python:

~~~python
from waterpipe_vibration import generate_dataset, load_dataset_plan

plan = load_dataset_plan("examples/dataset.yaml")
result = generate_dataset(plan, output_dir="datasets/example_run")
print(result.manifest)
~~~

## Outputs and reproducibility

A completed run writes:

~~~text
datasets/example_run/
├── manifest.csv                 # one row per requested condition and status
├── run_metadata.json            # model version, fixed constants, references
├── metadata/                    # resolved inputs and derived flow states
├── signals/                     # acceleration time histories in CSV form
└── figures/                     # RMS-versus-flow plot, when requested
~~~

Each signal has `time_s`, `ay_ms2`, `az_ms2`, flow rate, case name, and seed.
The `y` and `z` axes are orthogonal transverse directions; the pipe-centreline
(`x`) direction is intentionally outside this model's scope. A non-applicable
flow receives a manifest row with status=not_simulated and an explanation; it
never receives a fake signal.

For dataset generation, `seeds` are base seeds. The CSV `seed` is the applied,
case-specific realisation seed; the manifest and JSON metadata record its
mapping back to the base seed. Set `seed_strategy: common_random_numbers` only
for an explicitly paired numerical comparison: it intentionally reuses each
base seed across conditions and does not represent independent flow records.

The metadata distinguishes:

- **Expected RMS:** deterministic RMS implied by the force CSD and structural transfer function over the reported band.
- **Realised RMS:** RMS of one finite, seed-dependent random time history.

Different seeds legitimately yield different realised RMS values. Expected RMS is generally better for comparing input scenarios; an ensemble describes finite-record variability.

## Energy harvesting from a simulated two-axis trace

The vibration model can now drive a **separate**, one-way energy-harvester
simulation. A physical harvester senses motion along one transverse mounting
axis, so the package projects the two pipe accelerations onto a declared angle:

\[
a_b(t)=a_y(t)\cos\theta+a_z(t)\sin\theta.
\]

Here \(\theta=0^\circ\) means the harvester moves along `ay`, and
\(90^\circ\) means it moves along `az`. The projected base acceleration drives
a proof mass relative to the pipe. The harvester itself does **not** feed mass,
stiffness, or reaction forces back into the pipe model.

### Electromagnetic load-power model

For a linear electromagnetic harvester connected to a resistive load, the
package implements the coupled equations

\[
m\ddot z+c_m\dot z+kz+Ki=-m a_b(t),
\]
\[
L\dot i+(R_\mathrm{coil}+R_\mathrm{load})i=K\dot z,
\]
\[
P_\mathrm{load}(t)=R_\mathrm{load}i(t)^2.
\]

`z` is the proof-mass displacement relative to the pipe; `i` is coil current.
The required device inputs are proof mass, resonant frequency, mechanical
damping ratio, coil inductance and resistance, load resistance, the
electromagnetic coupling coefficient \(K\), mounting angle, and an optional
travel limit. They are deliberately explicit: the package does not choose or
fit them from a pipe trace. It writes relative motion, current, load voltage,
load power, coil loss, and mechanical-damping loss.

Use it directly from Python:

~~~python
import pandas as pd
from waterpipe_vibration import (
    ElectromagneticHarvesterProperties,
    simulate_electromagnetic_harvester,
)

pipe_trace = pd.read_csv("pipe_signal.csv")
harvester = ElectromagneticHarvesterProperties(
    proof_mass_kg=...,                 # measured / designed device input
    resonant_frequency_hz=...,         # measured / designed device input
    mechanical_damping_ratio=...,      # measured / designed device input
    coil_inductance_h=...,             # coil measurement
    coil_resistance_ohm=...,           # coil measurement
    load_resistance_ohm=...,           # declared electrical load
    coupling_coefficient_v_s_m=...,    # measured or EM-FEA value
    travel_limit_m=...,                # housing clearance, if known
)
result = simulate_electromagnetic_harvester(
    pipe_trace, harvester, transverse_axis_angle_deg=0.0,
)
print(result.average_power_w)
result.trace.to_csv("harvester_power_trace.csv", index=False)
~~~

If predicted relative motion exceeds a declared travel limit, the result is
flagged. It is **not** artificially scaled or clipped: doing so would invent
end-stop physics. A nonlinear impact/end-stop model would be needed before
using such a case as a device-design calculation.

### Legacy mechanical upper bound

The prior `flow_to_power.ipynb` used

\[
m\ddot z+b\dot z+kz=-m a_b(t), \qquad
P_\mathrm{upper}(t)=\eta b\dot z(t)^2,
\]

with a 1 g proof mass, 20 Hz resonance, \(Q=10\), 10 mm travel, and
\(\eta=1\). The package preserves this calculation as
`MechanicalUpperBoundProperties` and `simulate_mechanical_upper_bound`, but
labels its result **mechanical upper-bound power**. It assumes all damping is
harvestable and omits a coil, electrical load, parasitic loss, rectifier, power
management, and storage. It cannot be called delivered electrical power.

To reproduce that earlier illustrative comparison on the 12 independently
seeded pipe traces:

~~~bash
python generate_eh_power.py \
  --config examples/energy_harvesting_upper_bound.yaml \
  --output outputs/energy_harvesting_upper_bound
~~~

This creates per-case power traces, `power_summary.csv`, auditable JSON
metadata, and two figures in a new output directory. The sample configuration
does not overwrite or modify the pipe traces.

To apply the same legacy upper-bound workflow to the expanded nine-pipe,
36-trace library, use:

~~~bash
python generate_eh_power.py \
  --config examples/energy_harvesting_expanded_selection.yaml \
  --output outputs/energy_harvesting_expanded_selection
~~~

The executed [expanded-pipe EH notebook](notebooks/expanded_pipe_energy_harvesting.ipynb)
validates the 2D inputs, safely reuses or creates that batch output, tabulates
per-scenario peak upper bounds and travel utilisation, and writes a
`max_mean_upper_bound_power_by_configuration.csv` table plus additional
comparison figures. It preserves the original 1 g / 20 Hz / Q10 values, uses
the declared `ay` mounting direction, and flags rather than rescales a travel
limit exceedance.

### Energy-harvesting limitations

- An electrical result is conditional on device-specific inputs. Obtain the
  coupling coefficient from a coil/magnet measurement or electromagnetic FEA,
  and obtain damping and travel from a device model or test.
- The pipe traces currently have a 100 Hz sample rate and an approximately
  42 Hz anti-alias output band. A harvester tuned near or above 40 Hz requires
  a higher-rate pipe simulation before interpreting its power.
- The linear model excludes end stops, nonlinear springs/magnetic force,
  mounting compliance, rectification, DC-DC conversion, storage, and the
  harvester's structural feedback on the pipe. Treat it as a conditional
  component model, not an installed-system power guarantee.

## Applicability and limitations

Read this before using output.

- It applies only to straight, uniform, hydraulically smooth, circular, fully developed, incompressible, single-phase turbulent water flow.
- It does not model laminar or transition-flow wall pressure, bends, valves, fittings, pumps, pulsation, water hammer, cavitation, entrained gas, acoustic resonances, non-circular pipes, nonlinear supports, ovalisation, or two-way fluid–structure interaction.
- Material, wall thickness, support stiffness/boundary condition, damping, and sensor location can dominate response. They are explicit hypothetical inputs, not inferred facts about an experimental rig.
- Corcos coherence is a statistical transfer approximation. It is not an instantaneous CFD solution and cannot establish a particular rig's coherence.
- Results have not been experimentally calibrated or validated for an unknown test rig. A close fit to one dataset would not prove physical truth; it could compensate for unobserved mechanical parameters.
- Treat output as conditional synthetic data, never ground truth. Do not use it alone for safety, fatigue-life, compliance, or design-release decisions.

CFD can later supply externally resolved loads or compare statistics, but CFD-versus-this-model is a comparison of models unless linked to experiment.

## References

1. P. D. Lysak, “Modeling the Wall Pressure Spectrum in Turbulent Pipe Flows,” *Journal of Fluids Engineering* 128(2), 216–222 (2006), [doi:10.1115/1.2170125](https://doi.org/10.1115/1.2170125).
2. G. M. Corcos, “The Structure of the Turbulent Pressure Field in Boundary-Layer Flows,” *Journal of Fluid Mechanics* 18, 353–378 (1964), [doi:10.1017/S002211206400024X](https://doi.org/10.1017/S002211206400024X).
3. G. Grasso, M. Roger, and S. Moreau, *Journal of Sound and Vibration* (2021), [doi:10.1016/j.jsv.2020.115838](https://doi.org/10.1016/j.jsv.2020.115838).
4. M. P. Païdoussis, *Fluid-Structure Interactions: Slender Structures and Axial Flow*, Vol. 1, 2nd ed., Academic Press (2014).
5. D. E. Moulton et al., *Journal of Fluids and Structures* (2022), [doi:10.1016/j.jfluidstructs.2022.103664](https://doi.org/10.1016/j.jfluidstructs.2022.103664).
6. International Association for the Properties of Water and Steam, [IAPWS viscosity formulation](https://www.iapws.org/relguide/viscosity.html).
7. T. N. Phan et al., “Design Optimization and Comparison of Cylindrical Electromagnetic Vibration Energy Harvesters,” *Sensors* 21(23), 7985 (2021), [doi:10.3390/s21237985](https://doi.org/10.3390/s21237985).
8. Copper Development Association, *Copper Tube Handbook*, Table 14.2b, [Type L copper-tube dimensions](https://dev.copper.org/publications/pub_list/pdf/copper_tube_handbook.pdf).
9. ASME B36.10-2022 and B36.19-2022, nominal wrought steel and stainless-steel pipe dimensions, [ASME B36 committee overview](https://www.asme.org/codes-standards/about-standards/technology-highlights/product-standardization-and-specifications).
10. ASME B31.1, *Power Piping*, Table 121.5-1, suggested steel-pipe support spacing; see the [ASME B31 standards catalogue](https://www.asme.org/codes-standards/find-codes-standards?designatorCategory=B31&page=1&perPage=25&sortBy=bestselling&sortByDir=desc&type=Standards).
11. Dixon, *Sanitary & Hygienic Fittings Catalog* (2024), p. 118, [tube-hanger spacing guidance](https://dixonvalve.com/sites/default/files/documents/Dixon_Sanitary_Hygienic_Fittings_Catalog_2024.pdf).

