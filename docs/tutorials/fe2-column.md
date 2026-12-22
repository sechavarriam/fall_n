# Two scales: a reinforced-concrete column

This tutorial walks through `examples/fe2_column/main.cpp`. The program models the reference column
of the library with beam elements and takes the section response of its base element from a
local continuum model of that column segment, with Ko–Bathe concrete and embedded
Menegotto–Pinto bars. The column carries a constant axial load and then a lateral drift that
grows to 1 %, and the two scales are coupled two-way at every step. It brings together
{doc}`the reinforced-concrete column tutorial <rc-column>` and
{doc}`the two-scale tutorial <two-scales>`: the macro model, the bridge, the coordinator and the
coupled analysis are those of the cantilever of two scales, and the local model adds
reinforcement and a concrete that cracks.

The program works in m, MN and MPa. The summary and the CSV file give millimeters and
kilonewtons.

## The problem

| Quantity | Value |
|---|---|
| Column | `rc::reference_column`, 3.2 m along $z$, clamped at $z = 0$, 0.25 m × 0.25 m, eight 16 mm bars with centers 30 mm from the faces, $f'_c = 30$ MPa |
| Macro mesh | 8 two-node Timoshenko beams of 0.4 m, one section point each, small rotations |
| Upper elements | elastic fiber section of the column, $E_c = 30\,000$ MPa and $E_s = 200\,000$ MPa |
| Local model | the base element, 0.25 m × 0.25 m × 0.4 m, 2 × 2 × 2 Hex27; Ko–Bathe concrete for $f'_c = 30$ MPa (initial $E = 28\,500$ MPa, $\nu = 0.07$, $f_t = 2.9$ MPa, crack band 200 mm); eight three-node Menegotto–Pinto bars, $f_y = 420$ MPa, $b = 0.01$ |
| Local solve | Newton (PETSc SNES), converged when the residual has fallen to $10^{-3}$ of its initial value; a failed step is retried in sub-steps |
| Coupling | two-way, at most 20 staggered iterations, force tolerance $10^{-3}$, tangent tolerance $10^{-2}$ |
| Axial load $P$ | $0.10 f'_c A_g = 187.5$ kN, in 2 steps, then held |
| Drift | along $x$, from 0 to 1 % (32 mm) in 40 steps of 0.025 % |

The two scales meet at the section point of the base element. Downscaling moves both end faces of
the block as the rigid end sections of the beam. Homogenization takes the reactions of face B as
the section forces and condenses the stiffness of the block onto the face motions as the 6 × 6
section tangent $\mathbf D$, and `fall_n::fe2::ConjugateLocal` carries both to the section point at
mid-length. In each coupled step the analysis puts the affine law
$\mathbf s(\mathbf e) = \mathbf s_0 + \mathbf D\,(\mathbf e - \mathbf e_{ref})$ into that section
in place of its elastic fiber section, and iterates between the macro step and the local solve
until the macro and local section forces agree within the tolerances
{cite:p}`FeyelChaboche2000_FE2`. {doc}`The two-scale tutorial <two-scales>` and
{doc}`the explanation page <../explanation/two-scales>` describe these pieces.

The base shear is the reaction along $x$ at the top node, which holds the prescribed drift. No
other lateral force acts, so equilibrium makes it the shear at the base.

The program checks two things, with the references of the README of the example.

1. **Before the first crack.** The reference is an independent single-scale run of the same
   column under the same loads, whose base element has an elastic section with the 6 × 6 matrix
   $\mathbf D_P$, the homogenized tangent of the local model at the end of the axial load. The
   two runs do not agree to round-off, because the Ko–Bathe concrete is not linear before it
   cracks: its secant bulk and shear moduli fall as the octahedral stresses grow
   {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel`. Over the lateral steps before the first crack
   of the local model, the gap $\lvert V - V_{ref}\rvert / V_{ref}$ must stay below the bound
   $f\,\delta + 10^{-3} + 10^{-3}$ derived under [The first check](#the-first-check).
2. **Convergence of the two-way loop.** Every step must end with the stop reason `converged`,
   the force residual between the macro and local section forces at most $10^{-3}$ and the
   tangent residual at most $10^{-2}$, within 20 staggered iterations. A step accepted by a
   fallback regime does not count.

## Headers and constants

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa.'
:end-before: 'namespace {'
```

The program includes the two-scale headers of {doc}`the two-scale tutorial <two-scales>` and the
column sections of {doc}`the reinforced-concrete column tutorial <rc-column>`.

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Nodes 0 to 8 on the z axis'
```

The geometry and $f'_c$ come from `rc::reference_column`, a `constexpr` object
({doc}`../reference/api/rc`). The macro elements are the two-node beams `elem::Beam` of
{doc}`the frame tutorial <frame>`, with one section point each. `fall_n::fe2::ContinuumLocal<>` is
the continuum local model with small strains, and `fe2::ConjugateLocal<Block>` wraps it so that
its response is read at the section point. `local_tolerance` and `force_tolerance` are the two
solver tolerances that enter the bound of the first check.

## The column, its loads and its control law

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: '// Nodes 0 to 8 on the z axis'
:end-before: '// One accepted step of the two-scale run.'
```

The two runs build the same column, so the program writes its pieces once. `build_column` adds
nine nodes on the $z$ axis and eight two-node cells with the one-point rule. `load_column` clamps
the base, constrains $u_x$ of the top node before `setup()`, so that the control law can later
give it other values, and sets the reference load $-P$ along $z$ after `setup()`.

`loading` builds the control law with `fall_n::solve::make_control` from a lambda that is absolute
in the pseudo-time $p$, as {doc}`the reinforced-concrete column tutorial <rc-column>` explains. Over
the first two of the 42 steps it scales the reference load up to $P$, then it holds $P$ and moves
$u_x$ of the top node linearly from 0 to 1 % of $L$. `FALL_N_PETSC_CHECK` throws a
`fall_n::petsc::Error` when a PETSc call fails ({doc}`../reference/api/petsc`). `base_shear` reads
the reaction of the top node with `io::reaction`.

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: '// One accepted step of the two-scale run.'
:end-before: '// Runs the two-scale model and returns its steps and D_P'
```

`Step` holds what the program records per step of the two-scale run, among them $EI_y$, the entry
$(1, 1)$ of the homogenized tangent in the component order of `fall_n::mat::Timoshenko3D`.

## The PETSc session

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in {doc}`the first tutorial <first-model>`, the session starts and finalizes PETSc. The local
model owns a PETSc model and solver of its own, and every PETSc object lives in `run_two_scale` or
`run_reference`, both called from `run_all`.

## The macro model and the block

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: '// Every element gets the elastic fiber section;'
:end-before: '// The block of the base element:'
:dedent: 4
```

`ColumnModel{domain, rc::make_elastic_section(section)}` makes one beam per cell, each with a copy
of the elastic fiber section of the column, which has the fibers of the nonlinear section with
$E_c$ for every concrete fiber and $E_s$ for every bar. `fall_n::fe2::BeamBridge` is the macro side
of the coupling, as in the cantilever of two scales.

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: '// The block of the base element:'
:end-before: "// Ko-Bathe concrete of f'c and the default bars"
:dedent: 4
```

`fall_n::fe2::LocalSpec` describes the block: its width along the local $z$ axis of the beam, its
height along the local $y$ axis, the cell counts and the cell kind, here 2 × 2 × 2 Hex27. Its
`bars` list the longitudinal bars by their position in the section, area and diameter.
`fall_n::rc::place_bars` gives the positions of the eight bars of the column, at the corners and
the mid-sides, and `fall_n::rc::bar_area` the area $\pi d^2 / 4$ of one bar. `Coordinator::build`
lays the block on the segment of the base element that `extract_ends(0)` describes, with the bars
embedded in it as line cells along the axis ({doc}`../reference/api/fe2`).

## The local model

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: "// Ko-Bathe concrete of f'c and the default bars"
:end-before: 'NonlinearAnalysis solver{model};'
:dedent: 4
```

Built from $f'_c$, `ContinuumLocal` fills the cells with the Ko–Bathe concrete of
{cite:t}`Ko-Bathe2026_NewConcreteMaterialModel`, with the crack band given by the largest cell side
of the block, and the bars with the Menegotto–Pinto steel of
{cite:t}`MenegottoPinto1973_SteelHysteresis` with $E_s = 200\,000$ MPa, $f_y = 420$ MPa and
$b = 0.01$. Penalty ties hold the bar nodes to their host cells. The options set here depart from
the defaults of `fall_n::fe2::ContinuumLocalOptions`:

- `newton` gives every local solve up to 100 iterations, with `rtol` $= 10^{-3}$ and
  `atol` $= 10^{-10}$ MN, against 50, $10^{-2}$ and $10^{-6}$ by default.
- `first` takes the first ramp from zero in one increment without bisection, against 15
  increments and up to 6 bisections by default. The first solve happens at rest.
- `substep` with `fall_n::fe2::Substep::on_failure` retries a failed step in sub-steps from its
  start. By default every later step is one full step, and the local model switches to sub-steps
  for good after three consecutive failed steps.
- `tangent` turns off the correction of the condensed tangent, so $\mathbf D$ reaches the macro
  scale as the condensation gives it.
- `min_opening` $= 0$ makes every crack count in the crack summary, whatever its opening.
- `vtk` with `interval = 0` writes no snapshot.

`BeamBridge::find_site(0)` returns the section point of the base element, and the option
`fall_n::fe2::Station::midspan` of `ConjugateLocal` carries the forces and the tangent of face B to
it, at mid-length.

## The coupled analysis

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: 'NonlinearAnalysis solver{model};'
:end-before: 'solver.begin_incremental({.count = total_steps, .max_bisections = 0}, loading());'
:dedent: 4
```

The macro solver is a `fall_n::NonlinearAnalysis` of the column with its trace off.
`fall_n::fe2::Analysis` couples it to the site through `fall_n::fe2::CoupledModel`, in the two-way
mode, with up to 20 staggered iterations per step and the tolerances $10^{-3}$ on the force
residual and $10^{-2}$ on the tangent residual. `section` gives the size of the macro section,
which scales the residual norms. `initialize()` solves the local model once at the unloaded macro
state, and its response becomes the predictor of the first step.

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: 'solver.begin_incremental({.count = total_steps, .max_bisections = 0}, loading());'
:end-at: 'return {steps, tangent};'
:dedent: 4
```

The macro solver starts an incremental run of 42 steps with the control law and no bisection.
`Analysis::step()` advances one macro step and returns true when the analysis accepted it. A step
can also be accepted by a fallback regime that never met the exchange tolerance, so the program
reads `report().stop_reason` and stops at the first step whose stop reason is not
`fall_n::fe2::StopReason::converged`.

`responses()[0]` is the last response of the local model, its forces and tangent at the section
point. The tangent at the end of the axial load, step 2, is $\mathbf D_P$.
`analysis.model().locals()[0].inner()` reaches the `ContinuumLocal` inside its wrapper, and
`crack_report().num_cracked_points` counts its cracked material points. Each step records the
drift, the base shear, $EI_y$ of the tangent, the staggered iterations, the largest force residual
over the sites at acceptance and the cracked points.

## The single-scale reference

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: '// Base shear [MN] after every step of the same column'
:end-before: '// Runs both models, writes the CSV, prints the summary'
```

`run_reference` builds the same column with an elastic base element. `ElasticSection3D::set_matrix`
replaces the diagonal tangent of `fall_n::mat::ElasticSection3D` with the full 6 × 6 matrix
$\mathbf D_P$, so the base element responds as the local model did under $P$, linearized. The
other elements keep the elastic fiber section. The model takes the elements as built, as in
{doc}`the reinforced-concrete column tutorial <rc-column>`, and the same `load_column` and
`loading` give it the same supports, loads and control law. The run records the base shear after
every step.

## The first check

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: 'const rc::ColumnSpec section = rc::column_spec(specimen);'
:end-before: '// Check 1. A change delta of the secant EI'
:dedent: 4
```

`run_all` runs both models and fails at once when either run stopped early, which is how the
second check fails.

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: '// Check 1. A change delta of the secant EI'
:end-before: 'std::ofstream csv{"fe2_column.csv"};'
:dedent: 4
```

The bound has three terms, which the comment derives.

- $\delta$ is the largest change $\lvert EI_y / EI_{y,P} - 1\rvert$ of the local tangent since
  $P$. For a monotone path the secant bending stiffness of the base element lies between the
  tangents met, so it changes by at most $\delta$.
- $f$ is the share of the top drift due to the curvature of the base element. With one section
  point per element, at $x_i$, the moment there is $V (L - x_i)$, so element $i$ adds
  $V (L - x_i)^2 L_e / EI_i$ to the drift. $f$ is the term of the base element over the sum, and a
  change $\delta$ of its stiffness changes the base shear by $f\,\delta$ to first order. The shear
  flexibility, under 1 % of the drift, is left out.
- The first $10^{-3}$ is the local solve, which stops when its residual has fallen to $10^{-3}$ of
  its initial value and so leaves about that fraction of the force increment of the step in the
  local forces. The second $10^{-3}$ is the two-way loop, which accepts macro section forces within
  $10^{-3}$ of the local ones.

`EI_upper` is $EI_y$ of the elastic fiber section, 11.78 MN·m², read as the entry $(1, 1)$ of its
tangent.

```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
:start-at: 'std::ofstream csv{"fe2_column.csv"};'
:end-at: 'const bool passed = elastic_steps > 0'
:dedent: 4
```

The loop writes one CSV row per step. Over the lateral steps without a cracked point it updates
$\delta$, the gap and its bound, and keeps the largest ratio of the two. The program passes when at
least one step precedes the first crack, every ratio is at most 1 and the CSV file was written,
and `main` turns the result into the exit code 0 or 1.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_fe2_column
ctest --test-dir build-release -R "^example.fe2_column$" --output-on-failure
```

CTest runs the program under the name `example.fe2_column` in `build-release/examples`, where it
writes `fe2_column.csv`. The executable `build-release/fall_n_example_fe2_column` also runs on its
own and writes the file to its working directory. The program prints:

```text
fe2_column: L = 3.2 m, P = 187.5 kN, 8 beam elements, base element from a 2 x 2 x 2 hex27 block with 8 bars
  D_P: EA = 2044.7 MN, EI_y = 11.149 MN m^2; base element share of the drift f = 0.343
  check 1: 7 steps before the first crack, largest gap / bound 0.49
           at 0.175 % drift: base shear 5.877 kN, single-scale 5.919 kN, gap 6.99e-03, bound 1.45e-02
  check 2: staggered iterations per step [2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 8, 4, 5, 5, 3, 2, 2, 2, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 3, 3, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2]
           largest force residual 3.0e-04 (tolerance 1e-03)
  at 1.00 % drift: base shear 21.99 kN, single-scale 33.82 kN, local EI_y 4.51 MN m^2, 144 cracked points
  results per step in fe2_column.csv
  PASSED
```

$\mathbf D_P$ has $EA = 2044.7$ MN and $EI_y = 11.149$ MN·m², and the base element accounts for
$f = 0.343$ of the drift. Before the first crack, over the seven steps up to 0.175 % drift, $EI_y$
of the local tangent moves away from $EI_{y,P}$ by up to 3.7 %, and the gap stays below half its
bound at every step, 0.49 at most. At 0.175 % drift the two-scale column carries 5.877 kN against
5.919 kN of the single-scale one, a gap of $6.99 \times 10^{-3}$ against a bound of
$1.45 \times 10^{-2}$. The README of the example notes that a homogenized tangent off by a
constant factor, such as the element length of 0.4 m, would move the base shear of the reference
by more than 25 %, far above the bound.

Every step converges in the two-way loop. The steps before the first crack take 2 staggered
iterations, the cracking steps up to 8, and the largest force residual at acceptance is
$3.0 \times 10^{-4}$. A step takes 1 iteration when the law of the last accepted step, which
predicts it, already meets both tolerances. The first crack opens at 0.2 % drift, with a base
shear of 6.56 kN. At 1 % drift the local tangent has $EI_y = 4.51$ MN·m², 40 % of $EI_{y,P}$, 144
material points have cracked, and the base shear is 21.99 kN against 33.82 kN of the elastic
single-scale column. These values past the first crack are reported and not checked.

The section tangent that the local model returns is the condensed stiffness in chord
coordinates, face B relative to face A over the span length, and not the derivative of the
section forces with respect to the Timoshenko section strains. It changes the iteration path of
the two-way loop, and in the elastic case not the converged solution
({doc}`../explanation/limitations`).

`fe2_column.csv` has one row per step, the two steps of the axial load included (42 rows).

| Column | Meaning | Unit |
|---|---|---|
| `step` | step, 1 and 2 for the axial load | - |
| `drift_pct` | drift $100\,u_x / L$ of the top node | % |
| `top_displacement_mm` | lateral displacement $u_x$ of the top node | mm |
| `base_shear_kN` | base shear of the two-scale model, positive along $+x$ | kN |
| `reference_shear_kN` | base shear of the single-scale run with $\mathbf D_P$ at the base | kN |
| `EIy_MNm2` | $EI_y = D_{11}$ of the homogenized tangent of the local model | MN·m² |
| `iterations` | staggered iterations of the two-way loop | - |
| `force_residual` | force residual of the loop when the step was accepted | - |
| `cracked_points` | cracked material points of the local model | - |

:::{dropdown} Full listing of `examples/fe2_column/main.cpp`
```{literalinclude} ../../examples/fe2_column/main.cpp
:language: cpp
```
:::
