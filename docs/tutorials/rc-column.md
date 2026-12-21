# A reinforced-concrete column under cyclic drift

This tutorial walks through `examples/rc_column_cyclic/main.cpp`. The program models a
reinforced-concrete cantilever column with fiber-section beam elements, holds a constant axial load
on it and drives its top through cycles of lateral drift with Newton's method under displacement
control. It brings together the frame model of {doc}`the frame tutorial <frame>` and the fiber
section of {doc}`the fiber-section tutorial <fiber-section>`, and adds what a nonlinear analysis
needs, a control law and a loop that advances the analysis one step at a time.

The program works in m, MN and MPa. The CSV file and the printed summary give millimeters and
kilonewtons.

## The problem

The column is `fall_n::rc::reference_column`, the reference column of the library, with the default
values of `fall_n::rc::ReferenceColumn`. It is a column defined by the library, not a tested
specimen. The concrete follows the law of {cite:t}`KentPark1971_FlexuralMembersConfinedConcrete`,
with the confinement factor of Scott, Park and Priestley (1982) in the core, and the steel follows
the law of {cite:t}`MenegottoPinto1973_SteelHysteresis`.

| Quantity | Value |
|---|---|
| Height $L$ | 3.2 m along $z$, clamped at $z = 0$ |
| Section | 0.25 m × 0.25 m, eight 16 mm bars (corners and mid-sides), 30 mm from each face to the bar centers |
| Concrete | $f'_c = 30$ MPa, $E_c = 1000 f'_c = 30\,000$ MPa, $f_t = 0.02 f'_c$ with softening; core confined by ties at 80 mm, $\rho_s = 0.015$, $f_{yh} = 420$ MPa ($K = 1.21$) |
| Steel | $E_s = 200\,000$ MPa, $f_y = 420$ MPa, hardening ratio 0.01 |
| Fibers | 84 concrete fibers and 8 bars per section |
| Axial load $P$ | $0.10 f'_c A_g = 187.5$ kN, applied in 4 steps and then held |
| Protocol | two cycles $0 \to +A \to -A \to 0$ at drifts of 0.25, 0.5, 1 and 2 % ($A$ = 8, 16, 32 and 64 mm), 16 steps per segment, 384 lateral steps |
| Mesh | 4 elements of 4 nodes, 12 sections; small rotations, so no P-Δ effect |
| Solver | Newton with backtracking line search and a direct LU solve, up to 4 bisection levels per step |

The base shear is the reaction along $x$ at the top node, which holds the prescribed drift. No
other lateral force acts, so equilibrium makes it the shear at the base.

## Headers and constants

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa.'
:end-before: 'namespace {'
```

Besides the headers of {doc}`the frame tutorial <frame>`, the program includes
`fall_n/NonlinearAnalysis.hh`, the control laws of `fall_n/solve/Control.hh`, the displacement
protocols of `fall_n/bc/Cyclic.hh` and the column sections of `fall_n/rc/ColumnSpec.hh` and
`fall_n/rc/sections.hh`.

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Top displacement u_x of the protocol at the coordinate q'
```

`rc::reference_column` is a `constexpr` object, so its height and section enter constants, and so
do the amplitudes $A = $ drift $\cdot L$ of the protocol. `fall_n::bc::cyclic_step_count` counts its
steps: three segments per cycle, two cycles per level and 16 steps per segment give 384. The two
shears $V_y$ and $V_n$ come from the hand calculations of the README of the example, summarized
under [The checks](#the-checks) below.

`fall_n::elem::TimoshenkoBeam<4>` is the four-node isoparametric Timoshenko beam in 3D, with six
degrees of freedom per node and one section per integration station. Its transverse shear is
evaluated at the $N - 1 = 3$ stations of the quadrature rule of its cell and interpolated between
them, which removes shear locking as the element becomes slender. The rule must have exactly $N - 1$
points. Its kinematics are small rotations ({doc}`../explanation/elements`).

## The protocol and the base shear

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: 'using ColumnModel = Model<BeamElement>;'
:end-before: '// Builds and runs the model, writes the CSV'
```

`lateral_drift` is the protocol `fall_n::bc::cyclic_displacement` with two cycles per level. It
maps $q \in [0, 1]$ to the top displacement $u_x$: each cycle $0 \to +A \to -A \to 0$ takes three
segments of equal length in $q$, the middle one twice as fast, so 16 steps per segment move the top
by $A/16$ on the first and last segments and by $A/8$ from $+A$ to $-A$
({doc}`../reference/api/bc`).

`base_shear` reads the reaction of the top node with `io::reaction`, which assembles the
internal force of the elements that hold the node at the displacement of the model,
`Model::displacement()`, prescribed values included. It returns one entry per degree of freedom
of the node, in the order $u_x, u_y, u_z, \theta_x, \theta_y, \theta_z$, so entry 0 is the force
along $x$.

## The PETSc session

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in {doc}`the first tutorial <first-model>`, the session starts and finalizes PETSc, and every
PETSc object lives in `run()`.

## Mesh, section and elements

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: 'Domain<3> domain;'
:end-before: '// The fiber section of the specimen'
:dedent: 4
```

The `Domain<3>` gets 13 nodes on the $z$ axis and four four-node line cells,
`fall_n::mesh::Lagrange<3, 4>`, each with the three-point Gauss–Lobatto rule
`fall_n::gauss::Lobatto<3>`. A Gauss–Lobatto rule includes the ends of the cell, so one section sits
at the base, where the moment is largest ({doc}`../reference/api/gauss`).

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: 'domain.build();'
:end-before: '// Newton with backtracking and a direct LU solve'
:dedent: 4
```

`fall_n::rc::column_spec` turns the reference column into a `fall_n::rc::ColumnSpec`, the geometry,
materials and fiber subdivision of its section. `fall_n::rc::make_section` builds the nonlinear
fiber section of that specification as a `fall_n::Material<fall_n::mat::Timoshenko3D>`, with
Kent–Park concrete in four cover patches and a confined core, Menegotto–Pinto bars, elastic shear
and torsion, and the inelastic update ({doc}`../reference/api/rc`).

This time the program builds the elements itself. Each `TimoshenkoBeam` takes its cell and the
section, and copies the section into each of its three stations, so every station keeps fiber
histories of its own. `fall_n::Model{domain, std::move(elements)}` then deduces `Model<BeamElement>`
from the vector of elements. This constructor also serves element types that are not built from a
cell and a material alone.

The base is clamped with `fix`. `Model::prescribe(top, 0, 0.0)` constrains $u_x$ of the top node
before `setup()`, because only a degree of freedom constrained before `setup()` can later take other
values. The nodal load $-P$ along $z$ at the top goes in after `setup()`. It is the reference load,
which the control law scales.

## The analysis

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: 'model.add_load(top, 0.0, 0.0, -P, 0.0, 0.0, 0.0);'
:end-before: '// First run: the axial load grows to P'
:dedent: 4
```

`fall_n::NonlinearAnalysis` solves $\mathbf r(u) = \mathbf f_{int}(u) - \mathbf f_{ext} = 0$ with a
PETSc SNES and the Jacobian $K_T = \partial \mathbf r / \partial u$, both assembled element by
element. Its default solver profile is Newton with a backtracking line search and a direct LU solve,
and options of the PETSc options database apply on top of it ({doc}`../guides/solver-options`).
`set_log(fall_n::solve::Trace::off)` silences the step trace of this analysis.

`advance` takes one step. `NonlinearAnalysis::step()` advances one requested step and returns true
when it was accepted. `report()` describes the step. `converged` is true when the step reached its
target, and `by_residual` is true when the last attempt was accepted by the small-residual rule of
the profile although SNES reported divergence. The default profile has that rule switched off, and
the program still counts a step as converged only when SNES converged. `num_iter` sums the SNES
iterations of the step.

## The preload

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-at: '// First run: the axial load grows to P'
:end-before: 'std::ofstream csv{"rc_column_cyclic.csv"};'
:dedent: 4
```

A nonlinear analysis advances a pseudo-time $p$ from 0 to 1 in each incremental run, and a control
law sets the external force and the prescribed displacements for each $p$. `begin_incremental`
starts a run with $p = 0$ and the step $\Delta p = 1/4$, copies the current external force, the
load of `add_load`, as the reference load, and installs the control law, here the default
`fall_n::solve::LoadControl`, which scales the reference load by $p$. The top stays at the
prescribed $u_x = 0$. A sub-increment that fails is bisected, here up to 4 levels, before the step
fails. Every accepted step commits the material state of every element, which is the default commit
rule ({doc}`../explanation/solvers`, {doc}`../explanation/state`).

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-at: 'std::ofstream csv{"rc_column_cyclic.csv"};'
:end-at: 'record(0);'
:dedent: 4
```

`record` writes one row of the CSV file with the top displacement and the base shear. Row 0 is the
state after the preload. A failed step has no state of its own, since the analysis keeps the last
accepted one, so its row gives the target displacement, a shear of 0 and the flag 0.

## The cycles

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: 'record(0);'
:end-before: 'std::println("rc_column_cyclic: L = {} m, P = {:.1f} kN'
:dedent: 4
```

The second run starts with a second call of `begin_incremental`. `fall_n::solve::make_control`
wraps a callable `(p, f_full, f_ext, model)` as a control law. `f_full` is the reference load of the
run, the external force that the first run left, which is $P$, and `f_ext` the external force that
the residual $\mathbf r = \mathbf f_{int} - \mathbf f_{ext}$ reads. A law must be absolute in $p$,
which means that the state it sets depends on $p$ alone and never on earlier calls. The analysis can
then retry a step from a checkpoint by calling the law again ({doc}`../reference/api/solve`). This
one copies $P$ and writes `lateral_drift(p)` into $u_x$ of the top node with
`Model::set_prescribed`, so step $k$ of the run, at $p = k / 384$, takes lateral step $k$ of the
protocol.

`fall_n::solve::Start::converged` starts the run from the displacement of the model, the
equilibrium under $P$ that the first run reached. With the default, `fall_n::solve::Start::zero`,
the run would start its first iterations from $u = 0$ over the committed state of the preload. The
loop stops at the first step that fails.

## The checks

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-after: '// 1. Initial stiffness, with EI_y'
:end-before: 'return passed;'
:dedent: 4
```

`fall_n::rc::make_elastic_section` builds the elastic counterpart of the section, with the same
fibers, $E_c$ for every concrete fiber and $E_s$ for every bar. `Material::tangent()` without
arguments is the tangent of the virgin section. Its entry $(1, 1)$, the one of $\kappa_y$ in the
component order of `fall_n::mat::Timoshenko3D`, is $EI_y = \sum_f E_f A_f z_f^2$. The program
checks four things, with the reference values of the README of the example.

1. **Initial stiffness.** The secant stiffness $K_{sec}$ of the first lateral step (0.5 mm, before
   any fiber cracks) must satisfy $\lvert K_{sec} / (3 EI / L^3) - 1 \rvert \le 0.05$. The README
   gives $EI = 11.78$ MN·m² and $3 EI / L^3 = 1.0785$ MN/m. The model gives 1.0538 MN/m, a ratio of
   0.977. The shear flexibility $L / (k G A)$ of the Timoshenko element, with $k$ the shear
   correction factor, accounts for −0.5 %, and the tangent of the concrete already compressed by
   $P$, which lies below $E_c$ on the Kent–Park parabola, for about −1.8 %.
2. **Convergence.** Every step must converge, or `run()` returns false before the other checks.
3. **Strength at 2 % drift.** The base shear at the end of the first segment of the first 2 % cycle
   must lie in $[V_y, 1.5 V_n]$ with $V_y = M_y / L = 21.7$ kN and $V_n = M_n / L = 25.5$ kN. $M_y$
   comes from strain compatibility with the tension bars at $\varepsilon_y$ and the Kent–Park
   parabola without confinement or tension, which gives $M_y = 69.4$ kN·m. $M_n$ comes from the
   rectangular stress block of ACI 318-19 {cite:p}`ACI318_2019` with $\varepsilon_{cu} = 0.003$ and
   elastic–perfectly plastic steel, which gives $M_n = 81.5$ kN·m. The lower bound holds because 64
   mm of drift is past first yield, whose displacement is at most about 55 mm. The upper bound
   leaves room for what the hand values leave out, the confined core and the hardening of the steel.
   The model gives 24.3 kN.
4. **Stable hysteresis.** At each drift level, the largest $|V|$ of the second cycle over that of
   the first must satisfy $\lvert r - 1 \rvert \le 0.15$. The model gives 1.000, 1.000, 1.000 and
   0.980.

`run()` returns true when every check passes, and `main` turns that into the exit code 0 or 1.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_rc_column_cyclic
ctest --test-dir build-release -R "^example.rc_column_cyclic$" --output-on-failure
```

CTest runs the program under the name `example.rc_column_cyclic` in `build-release/examples`, where
it writes `rc_column_cyclic.csv`. The executable `build-release/fall_n_example_rc_column_cyclic`
also runs on its own and writes the file to its working directory. The README of the example gives
this output:

```text
rc_column_cyclic: L = 3.2 m, P = 187.5 kN, 4 four-node fiber elements, 4 preload and 384 lateral steps
  initial stiffness 1.0538 MN/m, 3 EI/L^3 = 1.0785 MN/m, ratio 0.977 (5 %)
  every step converged, 1133 Newton iterations
  shear at the first +2 % peak 24.31 kN, bounds 21.70 and 38.25 kN
  cycle 2 / cycle 1 peak shear, 0.25 to 2 %: [1.000, 1.000, 1.000, 0.980] (15 %)
  hysteresis in rc_column_cyclic.csv
  PASSED
```

`rc_column_cyclic.csv` has one row per lateral step, from step 0, the state after the axial load, to
step 384 (385 rows).

| Column | Meaning | Unit |
|---|---|---|
| `step` | lateral step, 0 after the axial preload | - |
| `drift_pct` | drift $100\,u / L$ of the top node | % |
| `top_displacement_mm` | lateral displacement $u_x$ of the top node | mm |
| `base_shear_kN` | base shear, positive along $+x$ | kN |
| `converged` | 1 when the step converged, 0 for a failed step (the run stops there) | - |

:::{dropdown} Full listing of `examples/rc_column_cyclic/main.cpp`
```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
```
:::

{doc}`The two-scale tutorial <two-scales>` replaces the section law of some beam sections with the
response of a local continuum model.
