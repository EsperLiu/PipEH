# Water-pipe vibration model

`waterpipe_vibration` simulates sideways vibration in straight, water-filled pipes. Supply the pipe dimensions, material, supports, water properties, and flow rate to generate two acceleration signals at a chosen sensor location. Each run saves the inputs and model assumptions alongside the signals.

> **Scope:** the results are synthetic predictions from published statistical flow models and a beam model of the pipe. Their accuracy depends on the assumed installation. Experimental validation is still required for engineering design or safety decisions.

The turbulent pressure spectrum follows Lysak (2006), and its spatial correlation follows Corcos (1964). The model uses their published constants. Pipe geometry, supports, damping, and sensor position are user inputs.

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

The repository includes the 36 expanded acceleration traces and
their energy-harvesting results so the notebook's input paths work immediately.
Older exploratory runs, environments, caches, and notebook checkpoints are
excluded. New simulation directories are ignored by Git by default;
select any additional data before sharing it. Saved notebook outputs may show
the original machine's project path; the runnable cells discover the checkout
location dynamically.

Run the package checks with `python -m pytest`. To regenerate the bundled
examples, use the dataset and energy-harvesting commands below with new, empty
output directories; the tools protect existing runs from overwriting.

This project currently has no software license specifying permission to reuse it.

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

To generate the original three representative pipe configurations, run:

~~~bash
python generate_dataset.py \
  --config examples/three_representative_water_pipes.yaml \
  --output outputs/three_representative_water_pipes
~~~

All three use ideal clamped ends, a midspan sensor, and a 1.5% damping ratio.
Holding these assumptions fixed makes it easier to compare pipe geometries.

### Expanded representative straight-pipe library

Ten-minute records for all nine configurations and 36 flow conditions are in
[`outputs/expanded_representative_water_pipes_2d_10min`](outputs/expanded_representative_water_pipes_2d_10min).
Each CSV in `signals/` contains 60,000 samples at 100 Hz, with the columns
`time_s`, `ay_ms2`, and `az_ms2`. The first 10 seconds of settling are discarded
before the recorded interval begins. Flow rate, seed, and pipe properties are
stored in the accompanying metadata and manifest. The resolved plan is
[`examples/expanded_representative_water_pipes_10min.yaml`](examples/expanded_representative_water_pipes_10min.yaml).
The uploaded CSVs were compacted after generation to remove repeated case
columns; the timestamps and acceleration values are unchanged.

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
OD × 0.065 in (16 gauge) A270 configuration. C1 uses a conservative 6 ft
building-services span selected for this study; H1 follows Dixon's 8 ft maximum
hanger-spacing guidance for 1--1.5 in tube; and the P1/W1/W2 lengths use
ASME B31.1 water-service suggested maximum support spacings of 12, 17, and
19 ft, respectively.

These references guide the choice of dimensions and span lengths. Support-spacing
tables address sustained sag and stress; vibration calculations also need the
stiffness of the supports. Here, `pinned-pinned` allows the pipe to rotate at
each end, while `clamped-clamped` restrains both translation and rotation.
S1, M1, L1, and SS2 use ideal rigid end restraints for comparison.
The B31.1 water-service spacing table assumes a fixed beam and excludes
concentrated loads. Using its span lengths with pinned ends is a separate
analytical assumption. Assess code compliance for each actual installation.

Polymer pipes, flexible hoses, buried mains, fittings, pumps, valves, and
pressure pulsation fall outside the current scope. They require additional
models for effects such as viscoelasticity, soil interaction, joints,
acoustics, and flow separation.

If a long run is interrupted, rerun the exact same plan with `--resume`.
The generator verifies the stored plan metadata, preserves complete signal and
metadata pairs, and writes only missing cases before rebuilding the manifest
and figure.

To simulate a single case from Python:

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

Flows outside the turbulent-pressure model's applicability range receive an explanation in the manifest. A signal is generated only for accepted cases.

## Inputs

Inputs use SI units unless the field name specifies another unit, such as L/h. The configuration separates the physical setup, published model constants, and numerical settings. Python input objects are immutable, which helps preserve the definition of each run.

### Physical scenario inputs

| Object | Important fields | Meaning |
|---|---|---|
| WaterProperties | density, kinematic viscosity, temperature/pressure labels | Liquid properties used in the flow calculation; supply density and viscosity explicitly. |
| PipeProperties | length, inner diameter, wall thickness, material density, Young's modulus | Geometry and linear elastic material properties. |
| MechanicalProperties | idealised support, damping ratio, sensor location | Mounting and measurement assumptions that can strongly affect response. |
| SimulationCase | flow rate and the objects above | One complete flow / structure / numerical scenario. |

WaterProperties.freshwater_20c() is a named reference state: 998.2 kg/m³ and 1.003e-6 m²/s at roughly 20 °C and 0.101325 MPa. For another water state, supply both density and kinematic viscosity explicitly and record their source.

### Published forcing-model constants

The code fixes the following constants at their published values:

| Constant | Value | Role |
|---|---:|---|
| von Kármán constant, κ | 0.40 | Lysak mean-flow / mixing-length closure |
| van Driest damping parameter | 25 | Lysak near-wall damping |
| core mixing constant | 0.14 | Lysak mixing-length expression |
| Cμ | 0.09 | Lysak turbulence closure |
| energy-wavenumber factor | 1.9 | Lysak spectral closure |
| Corcos streamwise decay, αx | 0.10 | Streamwise pressure coherence |
| Corcos circumferential decay, αs | 0.77 | Circumferential pressure coherence |

These empirical constants come from the cited literature. Every run records them in its metadata so the forcing assumptions can be checked.

### Numerical controls

`NumericalControls` sets the duration, settling time, integration time step, output sample rate, finite-element count, retained modal band, random seed, and axial quadrature resolution. Use these settings to check numerical convergence and reproduce a run.

Each seed produces a different random time history from the same statistical model. Choose seeds independently of the desired result; use several seeds to estimate variation between records.

## Theory: from flow rate to vibration

The calculation follows five steps, from the mean flow to acceleration at the sensor.

### 1. Flow rate becomes a turbulent flow state

For pipe inner diameter $D$, volumetric flow rate $Q$, and water kinematic viscosity $\nu$, the package computes

$$
U = \frac{4Q}{\pi D^2}, \qquad Re = \frac{UD}{\nu}.
$$

U is mean (bulk) pipe velocity. Re, the Reynolds number, compares inertia with viscosity. At very low Re, layers follow orderly paths (laminar flow). At high Re, velocity and pressure contain broadband turbulent fluctuations. The forcing model here is only for the latter situation.

Friction velocity $u_\tau$ is found from Lysak's published smooth-pipe relation (Eq. 58). It gives a wall-shear scale, with corresponding friction Reynolds number

$$
Re_\tau = \frac{u_\tau D}{\nu}.
$$

Cases with $Re < 4{,}000$ or $Re_\tau < 570$ are recorded as outside the model's scope. The latter threshold is the lower boundary of Lysak's pipe-flow comparisons. Cases above these thresholds still require the smooth-pipe, fully developed flow assumptions described below.

### 2. A cited statistical wall-pressure spectrum

Turbulence makes pressure at the pipe wall fluctuate. The package evaluates the one-sided wall-pressure power spectral density (PSD), $G_{pp}(f)$, from Lysak (2006), Eqs. 33 and 37–58. A PSD describes how the size of those fluctuations varies with frequency. Integrating it over a frequency band gives the pressure variance in that band.

Lysak's model estimates the spectrum from water properties, pipe diameter, bulk speed, and the published constants above. It assumes smooth walls and fully developed turbulent flow. The output describes pressure statistics; resolving the instantaneous pressure field would require a fluid-dynamics calculation.

### 3. A cited model of pressure coherence

A point PSD describes pressure at one location. To calculate the total force on the pipe, the model also needs the relationship between pressures at different locations. Corcos coherence supplies that relationship:

$$
\Gamma(\Delta x,\Delta s,\omega) =
e^{-\alpha_x\omega |\Delta x|/U}
e^{i\omega\Delta x/U}
e^{-\alpha_s\omega |\Delta s|/U}.
$$

In plain language:

- The complex phase factor represents turbulent structures travelling downstream.
- The axial decay says two positions become less similar with separation.
- The circumferential decay says the same around the pipe wall.

The circumferential term is wrapped periodically because the wall is a closed circle. Bulk velocity approximates the speed at which turbulent structures travel downstream. Both choices are assumptions in the spatial pressure model.

### 4. Direct pressure-to-mode projection

Only pressure that is uneven around the circumference can bend a round pipe. Uniform pressure expands or compresses it symmetrically and cancels in a transverse-force balance.

For bending mode $\phi_m(x)$, a transverse modal force has the form

$$
F_{m,y}(t) = \int_0^L \phi_m(x)R
  \int_0^{2\pi}p(x,\theta,t)\cos\theta\,d\theta\,dx.
$$

The implementation combines the Lysak PSD and Corcos coherence into a cross-spectral density (CSD), then projects that CSD directly into structural modal forces:

$$
S_{pp}(f) \longrightarrow S_{F_mF_n}(f).
$$

The calculation uses an analytic expression for the first circumferential component and numerical integration along the pipe. Spatial resolution can therefore be checked through convergence tests. Sampling the resulting force CSD produces random force histories whose statistics depend on flow through the Lysak and Corcos relationships.

### 5. Pipe response

The pipe is represented as an Euler–Bernoulli beam carrying steady internal fluid. The retained modal equation is

$$
M\ddot q + (C_s + UG)\dot q + (K_b - U^2K_c)q = F(t).
$$

$M$ includes pipe and contained-water inertia, $C_s$ contains declared structural damping, and $K_b$ is bending stiffness. The $UG$ and $U^2K_c$ terms are the standard steady internal-flow transport terms. Finite elements obtain the modes, and average-acceleration Newmark integration solves response.

The model filters and downsamples a **two-axis transverse acceleration trace**.
It writes `ay_ms2` and `az_ms2`, the two orthogonal bending directions normal
to the pipe centreline. Axial (`x`) acceleration is outside the current model.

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
(`x`) direction is outside this model's scope. An out-of-scope flow receives
a manifest row with `status=not_simulated` and an explanation.

For dataset generation, `seeds` are base seeds. The CSV `seed` is the applied,
case-specific realisation seed; the manifest and JSON metadata record its
mapping back to the base seed. Set `seed_strategy: common_random_numbers` only
for a paired numerical comparison, where reusing the same random sequence
across conditions is useful. Use `independent_case` for independent records.

The metadata distinguishes:

- **Expected RMS:** deterministic RMS implied by the force CSD and structural transfer function over the reported band.
- **Realised RMS:** RMS of one finite, seed-dependent random time history.

Expected RMS helps compare configurations without the variation introduced by a particular seed. A collection of simulated records shows how much finite-record RMS can vary.

## Energy harvesting from a simulated two-axis trace

The acceleration signals can drive an energy-harvester simulation. The current
harvester has one moving axis, whose orientation is specified relative to the
pipe's transverse axes. Its input acceleration is:

$$
a_b(t)=a_y(t)\cos\theta+a_z(t)\sin\theta.
$$

Here $\theta=0^\circ$ means the harvester moves along `ay`, and
$90^\circ$ means it moves along `az`. The projected base acceleration drives
a proof mass relative to the pipe. Coupling is one-way: the pipe response is
calculated first, so any change caused by attaching the harvester is omitted.

### Electromagnetic load-power model

For a linear electromagnetic harvester connected to a resistive load, the
package implements the coupled equations

$$
m\ddot z+c_m\dot z+kz+Ki=-m a_b(t),
$$

$$
L\dot i+(R_\mathrm{coil}+R_\mathrm{load})i=K\dot z,
$$

$$
P_\mathrm{load}(t)=R_\mathrm{load}i(t)^2.
$$

`z` is the proof-mass displacement relative to the pipe; `i` is coil current.
The required device inputs are proof mass, resonant frequency, mechanical
damping ratio, coil inductance and resistance, load resistance, the
electromagnetic coupling coefficient $K$, mounting angle, and an optional
travel limit. Supply these values from device measurements or design calculations.
The simulation writes relative motion, current, load voltage,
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

If relative motion exceeds the travel limit, the result is flagged and the
calculated trace is retained. Further use of that case for device design
requires a model of impacts against the housing or end stops.

### Legacy mechanical upper bound

The prior `flow_to_power.ipynb` used

$$
m\ddot z+b\dot z+kz=-m a_b(t), \qquad
P_\mathrm{upper}(t)=\eta b\dot z(t)^2,
$$

with a 1 g proof mass, 20 Hz resonance, $Q=10$, 10 mm travel, and
$\eta=1$. The package preserves this calculation as
`MechanicalUpperBoundProperties` and `simulate_mechanical_upper_bound`.
Its result is **mechanical upper-bound power**. It assumes all damping is
harvestable and omits a coil, electrical load, parasitic loss, rectifier, power
management, and storage. Delivered electrical power requires the device's
conversion efficiency and electrical losses.

To reproduce that earlier illustrative comparison on the 12 independently
seeded pipe traces:

~~~bash
python generate_eh_power.py \
  --config examples/energy_harvesting_upper_bound.yaml \
  --output outputs/energy_harvesting_upper_bound
~~~

This creates per-case power traces, `power_summary.csv`, JSON metadata, and
two figures in a new output directory. The input pipe traces are preserved.

To apply the same legacy upper-bound workflow to the expanded nine-pipe,
36-trace library, use:

~~~bash
python generate_eh_power.py \
  --config examples/energy_harvesting_expanded_selection.yaml \
  --output outputs/energy_harvesting_expanded_selection
~~~

The executed [expanded-pipe EH notebook](notebooks/expanded_pipe_energy_harvesting.ipynb)
checks the 2D input format, reuses or creates that batch output, tabulates
the largest mean upper-bound power across each configuration's tested flows
and its travel utilisation, and writes a
`max_mean_upper_bound_power_by_configuration.csv` table plus additional
comparison figures. It preserves the original 1 g / 20 Hz / Q10 values, uses
the declared `ay` mounting direction, and flags travel-limit exceedances.

### Energy-harvesting limitations

- An electrical result is conditional on device-specific inputs. Obtain the
  coupling coefficient from a coil/magnet measurement or electromagnetic FEA,
  and obtain damping and travel from a device model or test.
- The pipe traces currently have a 100 Hz sample rate and an approximately
  42 Hz anti-alias output band. A harvester tuned near or above 40 Hz requires
  a higher-rate pipe simulation before interpreting its power.
- The linear model excludes end stops, nonlinear springs/magnetic force,
  mounting compliance, rectification, DC-DC conversion, storage, and the
  harvester's structural feedback on the pipe. Estimating installed-system
  power requires those additional effects and losses.

## Applicability and limitations

- It applies only to straight, uniform, hydraulically smooth, circular, fully developed, incompressible, single-phase turbulent water flow.
- The current scope excludes laminar or transition-flow wall pressure, bends, valves, fittings, pumps, pulsation, water hammer, cavitation, entrained gas, acoustic resonances, non-circular pipes, nonlinear supports, ovalisation, and two-way fluid–structure interaction.
- Material, wall thickness, support stiffness, damping, and sensor location can dominate the response. The example configurations use assumed values for these properties; an actual installation requires its own inputs.
- Corcos coherence approximates the spatial relationship between pressure fluctuations. Its accuracy for a particular installation needs independent assessment.
- Experimental validation is outstanding. Agreement with one dataset can arise from compensating errors in uncertain mechanical properties, so validation needs several conditions and independent checks.
- Use the output as synthetic data with stated assumptions and uncertainty. Safety, fatigue-life, compliance, and design-release decisions require additional evidence.

CFD could supply resolved loads or help compare pressure and response statistics.
Agreement between simulations would provide a consistency check; measurements
would still be needed to establish accuracy for a real installation.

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

