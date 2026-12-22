# A cohesive crack: the notched beam in three-point bending

This tutorial walks through `examples/xfem_notched_beam/main.cpp`. The program bends a notched
plain-concrete beam in three points under displacement control. One cohesive crack plane runs
through the ligament above the notch, modeled with the small-strain enriched solid
`fall_n::xfem::Continuum` and the cohesive law of `fall_n::xfem` with linear softening. At every
step the program checks the energy balance of the run: the work of the load equals the energy
stored in the beam plus the energy that the cohesive law has dissipated. It builds a mesh node by
node as in
{doc}`the frame tutorial <frame>`, drives a nonlinear analysis one step at a time as in
{doc}`the reinforced-concrete column tutorial <rc-column>`, and adds the enriched element, its
crack plane and the quantities that it reports.

The program works in m, MN and MPa, with energies in MN·m = MJ. The summary and the CSV file give
millimeters, kilonewtons and joules.

## The problem

The dimensions and the concrete are those usually taken for the notched beam tested by Petersson
(1981). The program does not compare its load with his measurements, since the mesh is coarse and
the softening is linear, not the two-line curve of concrete.

| Quantity | Value |
|---|---|
| Beam | span $S = 2.0$ m (also the length), depth $D = 0.2$ m, thickness $b = 0.05$ m |
| Notch | depth $a_0 = 0.1$ m at midspan, one cell (24.7 mm) wide, ligament $b (D - a_0) = 50$ cm² |
| Concrete | linear elastic, $E = 30\,000$ MPa, $\nu = 0.2$ |
| Cohesive law | $f_t = 3.33$ MPa, $G_f = 124$ N/m, linear softening to zero at $\delta_f = 2 G_f / f_t = 74.5$ µm, $K_n = K_s = K_c = 10^8$ MPa/m, so the peak is at $\delta_0 = f_t / K_n = 0.033$ µm, consistent tangent |
| Mesh | 81 × 8 × 1 Hex8 cells of 24.7 × 25 × 50 mm without the 4 cells of the notch, 644 cells, 4 of them cut by the plane $x = S/2$ |
| Supports | $u_y = 0$ along both bottom end edges, $u_x = 0$ along the one at $x = 0$, $u_z = 0$ at one corner |
| Load | the four top nodes of the central column (a plate 24.7 mm wide) move down to $\delta = 1$ mm in 100 steps of 10 µm |
| Solver | Newton with backtracking line search and a direct LU solve, up to 4 bisection levels per step |

The cohesive law follows the fictitious crack model of
{cite:t}`HillerborgModeerPetersson1976_FictitiousCrack`. The traction rises linearly with the
effective opening to $f_t$ at $\delta_0$ and falls linearly to zero at $\delta_f$, so the area under
the curve is $G_f$. The crack is a strong discontinuity of the displacement inside the cut cells
{cite:p}`Wells2001_StrongDiscontinuityCohesive`. The load $P$ is the downward force that the
elements need at the plate nodes to hold the prescribed deflection $\delta$.

The check is an energy balance. At step $n$ the external work is the trapezoidal sum of the
load–deflection curve,

$$
W_n = \sum_{i \le n} \tfrac12 (P_i + P_{i-1})(\delta_i - \delta_{i-1}),
$$

and it must equal $U_n + \Gamma_n$, both computed from the converged state alone.

- $U = \tfrac12 \mathbf u^{\mathsf T} \mathbf f_{int}(\mathbf u)$, summed over the elements, is the
  stored energy. The bulk is linear elastic, and the cohesive law is secant-elastic at its
  history, a damaged spring in tension and a penalty spring in contact, so
  $\tfrac12 \mathbf u^{\mathsf T} \mathbf f_{int}$ is the elastic energy of the bulk plus that of
  the crack.
- $\Gamma = \sum_q A_q\,\Gamma(\kappa_q)$ is the energy that the law has dissipated, with $A_q$ the
  crack area of point $q$ and $\kappa_q$ the largest effective opening
  $\sqrt{\langle\delta_n\rangle^2 + \lvert\boldsymbol\delta_t\rvert^2}$ that the point has reached at
  the converged steps. Per unit area, a point has dissipated the work of the envelope up to $\kappa$
  less the energy $\kappa\,t(\kappa)/2$ that an unloading along the secant returns. With
  $t(\kappa) = f_t (\delta_f - \kappa)/(\delta_f - \delta_0)$ on the softening branch this is

  $$
  \Gamma(\kappa) = \frac{f_t \delta_0}{2} + \int_{\delta_0}^{\kappa} t\,\mathrm ds -
  \frac{\kappa\,t(\kappa)}{2} = G_f\,\frac{\kappa - \delta_0}{\delta_f - \delta_0},
  $$

  zero below $\delta_0$ and $G_f$ beyond $\delta_f$.

$U$ and $\Gamma$ depend on the converged state alone, so the gap $W - U - \Gamma$ is the error of the
trapezoidal sum, and the tolerance of the check bounds that error ([The balance](#the-balance)
below).

## Headers and constants

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa (MN/m²);'
:end-before: 'namespace {'
```

`fall_n/xfem.hh` is the umbrella header of `fall_n::xfem`, which `fall_n/fall_n.hh` does not
include ({doc}`../reference/api/xfem`). `fall_n/solve/Control.hh` holds the displacement control.

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Id of the grid node (i, j, k)'
```

An odd number of cells along $x$ puts the plane $x = S/2$ through the middle of the central column
of cells, and four of the eight rows lie below the ligament. `crack_stiffness` $K_n$ is a penalty
that keeps the uncracked plane nearly rigid, with $\delta_0 = 0.04\,\%$ of $\delta_f$. `BeamModel`
names the model type, a model of enriched solids.

## The mesh

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: '// Id of the grid node (i, j, k)'
:end-before: '// Γ(κ), the energy dissipated per unit area'
```

`build_beam` adds a grid of nodes, two layers through the thickness, and one Hex8 cell
`fall_n::mesh::Lagrange<3, 2, 2, 2>` with the 2 × 2 × 2 Gauss–Legendre rule per grid cell. It skips
the cells of the central column below the ligament, which leaves the notch open. The corners of a
cell go in the tensor order of the cell, $x$ fastest, then $y$, then $z$, which the bits of the
corner index `c` give.

## The dissipated energy and the samples

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: '// Γ(κ), the energy dissipated per unit area'
:end-before: '// Reads the converged state.'
```

`dissipated_per_area` is $\Gamma(\kappa)$ of the previous section, clamped to $[0, G_f]$. A
`Sample` holds what the program reads from each converged step.

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: '// Reads the converged state.'
:end-before: '// Builds and runs the model, writes the CSV'
```

`measure` reads the deflection of the plate from the first plate node and the load as the sum of
the downward reactions of the plate nodes, with `io::reaction` as in
{doc}`the reinforced-concrete column tutorial <rc-column>`.

The energies come from the elements. `gather` extracts the element vector of the displacement of
the model, enriched degrees of freedom included, and `internal_force` returns the internal force
of the element for it, bulk and cohesive traction together, so each element adds
$\tfrac12 \mathbf u_e^{\mathsf T} \mathbf f_e$ to $U$. `is_cut` tells whether the crack plane cuts
the cell. For a cut cell, `crack_records` returns one `fall_n::mat::CrackRecord` per point of its
crack surface, with the jump $[\![\mathbf u]\!]$ as `displacement`, the normal opening
$\delta_n$ as `opening_1` and the normal of the plane as `normal_1`. The program splits the jump
into the opening and the slip $\boldsymbol\delta_t = [\![\mathbf u]\!] - \delta_n \mathbf n$, raises
the history $\kappa_q$ of the point to its effective opening, with the mode-mixity weight 1, and
adds $\Gamma(\kappa_q)$ times the crack area of the point to $\Gamma$. The vector `kappa` keeps the
histories across steps, one entry per crack point in the order of the elements.

## The PETSc session

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in {doc}`the first tutorial <first-model>`, the session starts and finalizes PETSc, and every
PETSc object lives in `run()`.

## The model

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: 'Domain<3> domain;'
:end-before: '// Line supports: u_y = 0 at both bottom ends'
:dedent: 4
```

`fall_n::xfem::PlaneLevelSet` is the signed distance $\varphi(\mathbf x) = \mathbf n \cdot
(\mathbf x - \mathbf x_0)$ to the crack plane, here through $(S/2, 0, 0)$ with the normal
$\mathbf e_x$ {cite:p}`ChessaBelytschko2004_LevelSetXFEM`. `fall_n::xfem::CohesiveParameters`
holds the cohesive law: the normal and shear stiffness of the uncracked plane, $f_t$, $G_f$, the
weight of the slip in the effective opening, the penalty stiffness in contact and the tangent of
the law, here the consistent one. The softening is linear by default.

Every element gets the cell, the material of the bulk, the plane and the law. Only the cells that
the plane cuts, the four cells of the ligament, enrich their nodes with the shifted Heaviside
function $H(\varphi(\mathbf x)) - H(\varphi(\mathbf x_I))$, so that inside them the displacement
jumps across the plane by $[\![\mathbf u]\!] = 2 \sum_I N_I \mathbf a_I$, with $\mathbf a_I$ the
enriched degrees of freedom of node $I$. `Model{domain, std::move(elements)}` takes the elements as
built ({doc}`../explanation/elements`).

## Supports and the loading plate

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: '// Line supports: u_y = 0 at both bottom ends'
:end-before: '// Newton with backtracking and a direct LU solve, the default profile'
:dedent: 4
```

`Model::prescribe(node, dof)` constrains one degree of freedom of one node, to 0 by default. The
two bottom end edges hold $u_y$, the left one also $u_x$, and one corner holds $u_z$, which
makes the beam simply supported and removes its rigid-body motions. The four top nodes of
the central column hold $u_y$ as well, and each becomes a
`fall_n::solve::DisplacementControl::Target` with the value $-\delta$ at the end of the run. A
controlled degree of freedom must be constrained before `setup()`, since the control law changes
only the values.

After `setup()` the program counts the cut cells and sums their crack areas from `cut_report(0)`,
the report of the integration of plane 0 in each cell. They add up to the ligament,
$b (D - a_0) = 50$ cm².

## The analysis

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: '// Newton with backtracking and a direct LU solve, the default profile'
:end-before: '// Tolerance of the balance.'
:dedent: 4
```

`fall_n::NonlinearAnalysis` solves each step with its default profile, Newton with a backtracking
line search and a direct LU solve. `begin_incremental` starts a run of 100 steps with up to 4
bisection levels per step and the control law `fall_n::solve::DisplacementControl`, which sets each
target to $p$ times its value, so step $k$ moves the plate down by $k \cdot 10$ µm
({doc}`../reference/api/solve`). The loop stops at the first step that is not accepted, does not
converge or is accepted only by the small-residual rule, and measures every converged state.

## The balance

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: '// Tolerance of the balance.'
:end-before: 'const bool passed = steps == num_steps'
:dedent: 4
```

On a step of length $h$ the trapezoidal rule errs by at most $h^2 V / 8$, with $V$ the variation
of the slope $P'$ within the step, so it integrates a straight piece of the curve exactly. Each
sampled slope $s_i = \Delta P / \Delta \delta$ is a mean of $P'$ over its step, so where $P'$ is
monotone over three steps, $V \le \lvert s_i - s_{i-1}\rvert + \lvert s_{i+1} - s_i\rvert$. The
tolerance of step $n$ sums these bounds up to $n$ and adds $10^{-9} W_n$ for round-off. The loop
accumulates $W$ and the bound, writes one CSV row per step and keeps the largest ratio of
$\lvert W - U - \Gamma\rvert$ to the tolerance.

The discrete model is piecewise linear. By symmetry the jump has no slip, and every crack point
follows a straight branch of its law, elastic, softening, unloading along the secant, in contact or
fully open. The load–deflection curve is therefore made of straight pieces, with a kink wherever a
point changes branch, and only the steps with a kink add to $W - U - \Gamma$.

```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
:start-at: 'const bool passed = steps == num_steps'
:end-at: 'return passed;'
:dedent: 4
```

The program passes when all 100 steps converge, the largest ratio is at most 1 and the CSV file
was written. `run()` returns that result, and `main` turns it into the exit code 0 or 1.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_xfem_notched_beam
ctest --test-dir build-release -R "^example.xfem_notched_beam$" --output-on-failure
```

CTest runs the program under the name `example.xfem_notched_beam` in `build-release/examples`,
where it writes `xfem_notched_beam.csv`. The executable
`build-release/fall_n_example_xfem_notched_beam` also runs on its own and writes the file to its
working directory. The program prints:

```text
xfem_notched_beam: 644 Hex8 cells, 4 cut by the crack plane over 50.00 cm^2 = b (D - a0); 100 of 100 steps converged, 139 Newton iterations
  peak load 0.8890 kN; at 1.00 mm: P = 0.1297 kN, W = 0.517705 J, U = 0.064833 J, Gamma = 0.452942 J = 73.1 % of G_f b (D - a0)
  energy balance: largest |W - U - Gamma| = 1.02e-04 J, at most 0.447 of the trapezoidal error bound (limit 1)
  wrote xfem_notched_beam.csv
PASSED
```

The largest gap $\lvert W - U - \Gamma\rvert$ is $1.0 \times 10^{-4}$ J, about $2 \times 10^{-4}$ of
$W$ and at most 0.447 of the tolerance. The load peaks at 0.889 kN at $\delta = 0.54$ mm. At
$\delta = 1$ mm it has fallen to 0.130 kN, and $\Gamma = 0.453$ J is 73 % of
$G_f\,b (D - a_0) = 0.620$ J. The README of the example notes that the top of the ligament is still
in compression at that deflection, so the crack has not separated the beam, and the dissipated
energy cannot yet be compared with $G_f$ times the ligament area. These results are reported and
not checked.

`xfem::Continuum` supports hexahedral cells only, and beyond small strain it is experimental
({doc}`../explanation/limitations`).

`xfem_notched_beam.csv` has one row per step, from step 0, the unloaded beam, to step 100 (101
rows).

| Column | Meaning | Unit |
|---|---|---|
| `step` | step number, 0 before the load | - |
| `deflection_mm` | deflection $\delta$ of the loading plate, positive downward | mm |
| `load_kN` | load $P$ on the plate, positive downward | kN |
| `work_J` | external work $W$, trapezoidal sum of $P$ over $\delta$ | J |
| `stored_J` | stored energy $U = \tfrac12 \mathbf u^{\mathsf T} \mathbf f_{int}(\mathbf u)$ of the bulk and the crack | J |
| `dissipated_J` | energy $\Gamma$ dissipated by the cohesive law | J |
| `tolerance_J` | tolerance of the balance $\lvert W - U - \Gamma\rvert$ at this step | J |

:::{dropdown} Full listing of `examples/xfem_notched_beam/main.cpp`
```{literalinclude} ../../examples/xfem_notched_beam/main.cpp
:language: cpp
```
:::

{doc}`The two-scale tutorial <two-scales>` couples a frame model with continuum models of its
members.
