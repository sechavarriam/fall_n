# Two scales: an FE² cantilever

This tutorial walks through `examples/fe2_cantilever/main.cpp`, the smallest two-scale (FE²)
analysis of fall_n. An elastic beam cantilever takes the section response at two of its section
points from local continuum models, and the program runs the analysis one-way and two-way. It builds
on the frame model of {doc}`the frame tutorial <frame>`.
{doc}`The explanation page <../explanation/two-scales>` covers the method and its options in more
depth.

The program works in m, MN and MPa.

## The problem

The macro scale is a cantilever on the $x$ axis, clamped at $x = 0$, of two-node Timoshenko beams
(`fall_n::elem::Beam`) with one section point each, at mid-span, and an elastic section. A tip force
acts in two equal load steps. At two sites a local model replaces the section law, a prism of the
length and the section of the element made of 2 × 2 × 4 quadratic hexahedra (Hex27) of an isotropic
linear elastic material.

| Quantity | Value |
|---|---|
| Span $L$ | 3.0 m along $x$, clamped at $x = 0$, 8 elements of 0.375 m |
| Section | 0.30 m wide (local $z$) × 0.50 m high (local $y$) |
| Material | $E = 30\,000$ MPa, $\nu = 0$ ($G = 15\,000$ MPa), shear correction factor $k = 5/6$ |
| Tip force | $F_x = 0.5$ MN, $F_y = 0.05$ MN, $F_z = 0.02$ MN, in two equal load steps |
| Sites | section points of element 0 (at the clamp) and element 4 |
| Local model | prism of the element, 2 × 2 × 4 Hex27, isotropic linear elastic |

The two scales meet at the sites. Downscaling moves both end faces of a prism as the rigid end
sections of its beam element, each face node taking the displacement of the plane section.
Homogenization takes the reactions of face B, the end at $\xi = +1$, as the section forces
$\mathbf s = (N, M_y, M_z, V_y, V_z, T)$, and condenses the stiffness of the prism onto the face
motions as the 6 × 6 section tangent $\mathbf D$. The wrapper `fall_n::fe2::ConjugateLocal` carries
both from face B to mid-span, where the beam has its section point. The bridge then puts into that
section the affine law

$$
\mathbf s(\mathbf e) = \mathbf s_0 + \mathbf D\,(\mathbf e - \mathbf e_{ref}),
$$

with $\mathbf s_0$ the homogenized forces at the reference strain $\mathbf e_{ref}$, in place of the
elastic section law. The method follows FE² {cite:p}`FeyelChaboche2000_FE2`, with one deviation that
the comments of `fall_n::fe2::Analysis` state. The local model is a domain of the size of the
member, driven by the kinematics of the beam, and not a small volume element driven by the strain of
one material point.

The analysis runs twice. One-way (`fall_n::fe2::Coupling::one_way`) takes a macro step with the
macro section law and then solves the local models at the macro state reached, and nothing returns
to the macro scale. Two-way (`fe2::Coupling::two_way`) iterates between the macro step and the local
solves, injecting the local responses, until the macro and local forces agree within the tolerances.

The program checks three things, with the references of the README of the example.

1. **Section stiffness.** The homogenized tangent gives $EA = E A$, $EI_y = E I_y$ and
   $EI_z = E I_z$ within 1 %, 2 % and 2 %. With $\nu = 0$, uniform stretch and pure bending are
   exact solutions of 3D elasticity in which the section does not deform in its own plane. The rigid
   faces therefore do not restrain them, and quadratic hexahedra contain these fields, so the three
   stiffnesses agree to round-off. With $\nu > 0$ the faces would hold back the Poisson contraction
   and stiffen the prism.
2. **Equilibrium between scales.** In both runs, $N$, $M_y$ and $M_z$ of each local model match the
   macro section forces at its site within 1 %.
3. **Tip deflection.** In the two-way run the tip deflections along $y$ and $z$ match the Timoshenko
   cantilever within 2 %,

   $$
   \delta = \frac{P L^3}{3 E I} + \frac{P L}{k G A},
   $$

   with $(P, I) = (F_y, I_z)$ and $(F_z, I_y)$, which gives $\delta_y = 4.880 \times 10^{-3}$ m and
   $\delta_z = 5.365 \times 10^{-3}$ m.

The cantilever is statically determinate, so its section forces follow from equilibrium alone. Since
the homogenized $EA$ and $EI$ equal those of the beam, the curvatures are the same in both runs too.
The two runs differ only in the shear strain of the two coupled elements. The prism resists a
transverse motion of face B by shear and by bending in double curvature, so the shear term of its
tangent is smaller than $k G A$. The two-way run gives that term to the macro section, which raises
the tip deflections by less than 0.1 %, toward $\delta$. The beam alone falls short of $\delta$ by
$1/(4 n^2)$ of the bending part, about 0.38 % of $\delta$ for $n = 8$, and the two-way result lies
0.31 % below $\delta$. Shear forces are not compared, since for the same reason the shear force of
the prism differs from the macro one in the one-way run.

## Headers and constants

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa.'
:end-before: 'namespace {'
```

The two-scale types live in namespace `fe2`, one header each ({doc}`../reference/api/fe2`).

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Two-node beam with small rotations. The macro model stores the beams by value'
```

The section has its width $b$ along the local $z$ axis of the beam and its height $h$ along the
local $y$ axis, so `Iy` $= h b^3 / 12$ and `Iz` $= b h^3 / 12$. `coupled` lists the elements that
host a local model.

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: 'constexpr std::array<double, 3> tip_force{0.5, 0.05, 0.02};'
:end-before: '// Builds both scales, runs the load steps in the mode'
```

`fall_n::fe2::ContinuumLocal<>` is the continuum local model, with the small-strain formulation by
default. `fe2::ConjugateLocal<Block>` wraps it and decides how the macro state reaches it and at
which section its response goes back. `Errors` collects the largest relative errors of the first two
checks over all steps and sites.

## The PETSc session

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in {doc}`the first tutorial <first-model>`, the session starts and finalizes PETSc. Each local
model owns a PETSc model and solver of its own, and all of them live in `run`, called from
`run_all`.

## The macro model

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: '// Macro mesh: nodes 0 to n on the x axis'
:end-before: '// The bridge reads the macro beams'
:dedent: 4
```

`run` builds both scales for one coupling mode. The macro model is the frame model of
{doc}`the frame tutorial <frame>`, with nodes on the $x$ axis, two-node line cells with one
Gauss–Legendre point, an elastic section law, a clamp at $x = 0$ and the tip force as a nodal load
after `setup()`.

## The bridge and the prisms

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: 'model.add_load(num_elements, tip_force[0], tip_force[1], tip_force[2], 0.0, 0.0, 0.0);'
:end-before: '// Each site couples the section point of its element'
:dedent: 4
```

`fall_n::fe2::BeamBridge` is the macro side of the coupling. It reads the section kinematics that
drive the local models and puts their homogenized laws into the beam sections. Built from a model
that stores its beams by value, it takes its beam type from the model.

`BeamBridge::extract_ends(e)` returns the section states of the two ends of element `e`, face A at
$\xi = -1$ and face B at $\xi = +1$, with their positions and the local $y$ axis.
`fall_n::fe2::Coordinator` collects them (`add`) and `build` lays one box of hexahedra on the
segment of each element, with the cell counts, the cell kind and the section size of
`fall_n::fe2::LocalSpec`, the width along the local $z$ axis of the beam and the height along its
local $y$ axis. On both end faces every node takes the displacement of the Timoshenko end section, a
rigid section with its rotation linearized,
$\mathbf u = \mathbf R^{\mathsf T}(\mathbf u_c + \boldsymbol\theta \times (0, y, z))$
{cite:p}`Timoshenko1921`. `domains()` returns the built local domains in the order of registration.

## The local models

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: '{.width = b, .height = h, .nx = 2, .ny = 2, .nz = 4, .hex_order = mesh::Hex::hex27});'
:end-before: 'NonlinearAnalysis solver{model};'
:dedent: 4
```

Each `Block` is a `ContinuumLocal` on one local domain. `fall_n::fe2::Materials` holds the
prototypes that every cell copies when the model is built, `concrete` for the hexahedra and `steel`
for the embedded bars. The prisms have no bars, so the default steel is not read. The constructor
that takes $f'_c$ instead builds Ko–Bathe concrete and Menegotto–Pinto bars. The VTK files go to
`vtk.directory` of the options, the working directory by default. The options set here depart
from the defaults of `fall_n::fe2::ContinuumLocalOptions`:

- `newton` gives every local solve at most 20 iterations and the tolerances `atol` $= 10^{-12}$ MN
  and `rtol` $= 10^{-12}$, against 50, $10^{-6}$ and $10^{-2}$ by default.
- `first` takes the first ramp from zero in one increment without bisection, against 15 increments
  and up to 6 bisections by default.
- `tangent` turns off the correction of the condensed tangent, so the response carries $\mathbf D$
  as the condensation gives it. By default every diagonal entry of $\mathbf D$ below a floor of 1 is
  raised to it, one number for entries of different dimensions.
- `vtk` with `interval = 0` writes no snapshot.

`BeamBridge::find_site(e)` returns the site of element `e`, the section point nearest to $\xi = 0$,
which for a one-point element is its only one, at mid-span. Each site pairs with a `SiteModel` whose
option `fall_n::fe2::Station::midspan` reduces the forces and the tangent of face B to mid-span.
`fall_n::fe2::CoupledModel` holds the bridge and the pairs of sites and local models.

## The analysis

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: 'fe2::CoupledModel sites{bridge, std::move(locals)};'
:end-before: 'solver.begin_incremental({.count = num_steps, .max_bisections = 0});'
:dedent: 4
```

The macro solver is a `fall_n::NonlinearAnalysis` of the macro model, with its trace off.
`fall_n::fe2::Analysis` couples it to the sites and takes its settings from
`fall_n::fe2::AnalysisOptions`. `coupling` selects the mode. `max_iter` caps the staggered
iterations of a two-way step (4 by default, and the two-way mode runs with a cap of at least 2).
`rtol` holds the tolerances on the force and tangent residuals between the scales (0.05 each by
default), and `section` gives the size of the macro section, which scales the residual norms. The
one-way run ignores the cap and the tolerances.

`Analysis::initialize()` solves every local model once at the current macro state, here the unloaded
one, before the first coupled step. Its responses become the predictor of the first two-way step. It
returns true when every local solve succeeded. `reference` holds $E A$, $E I_y$ and $E I_z$ for the
first check.

## Load steps

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: 'const std::array<double, 3> reference{E * A, E * Iy, E * Iz};'
:end-before: 'return io::translation(model, num_elements);'
:dedent: 4
```

The macro solver starts an incremental path of two load steps under load control. `Analysis::step()`
advances one macro step in the mode of the options and returns true when the step was accepted. In
the two-way mode a step can also be accepted by a fallback regime that never met the exchange
tolerance. `report()` tells the two apart, and only
`stop_reason == fall_n::fe2::StopReason::converged` means that the tolerances accepted the exchange.
The program fails a two-way step that did not converge in that sense. `report().num_iter` counts the
staggered iterations.

`Analysis::responses()` holds the responses of the last local solve in site order, the forces and
the tangent at mid-span. `bridge().extract(site)` reads the macro section at a site, its generalized
strain and its resultants. The program updates the errors of the first two checks and writes one CSV
row per step and site. `run` returns the tip translation of the macro model, or nothing when a step
fails.

## Both runs and the check

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-after: 'bool run_all()'
:end-before: '} // namespace'
```

`run_all` runs the one-way and the two-way analyses into one CSV file, then compares the two-way tip
deflections with the closed form. The program passes when the largest relative errors satisfy
$EA \le 0.01$, $EI_y \le 0.02$, $EI_z \le 0.02$ and $N, M_y, M_z \le 0.01$ over all steps, sites and
both runs, and the two-way tip error is at most 0.02. Every step of both runs must also be accepted,
and every two-way step must converge, or `run` returns nothing and `run_all` false. `main` turns the
result into the exit code 0 or 1.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_fe2_cantilever
ctest --test-dir build-release -R "^example.fe2_cantilever$" --output-on-failure
```

CTest runs the program under the name `example.fe2_cantilever` in `build-release/examples`, where it
writes `fe2_cantilever.csv`. The executable `build-release/fall_n_example_fe2_cantilever` also runs
on its own and writes the file to its working directory. The README of the example gives this
output:

```text
fe2_cantilever: L = 3 m, 8 beam elements, prisms of 2 x 2 x 4 hex27 at elements 0 and 4
  one_way  step 1: 1 staggered iteration(s)
  one_way  step 2: 1 staggered iteration(s)
  two_way  step 1: 1 staggered iteration(s)
  two_way  step 2: 1 staggered iteration(s)
  tip u_y: one-scale beam 4.861250e-03 m, two-way 4.864688e-03 m, closed form 4.880000e-03 m
  tip u_z: one-scale beam 5.344500e-03 m, two-way 5.349367e-03 m, closed form 5.365333e-03 m
  relative errors: EA 9.5e-15, EI_y 1.5e-14, EI_z 6.2e-15 (1e-2, 2e-2, 2e-2); N, M_y, M_z 1.7e-13 (1e-2); tip 3.1e-03 (2e-2)
  results per step and site in fe2_cantilever.csv
  PASSED
```

Each two-way step converges in one staggered iteration. The predictor of a step is the local law of
the last accepted state, and in the elastic case that law is already the fixed point.
`fe2::ContinuumLocal` also logs the first ramp of each prism through the message log of the library
at the debug level, which the default level hides.
`fall_n::util::set_level(fall_n::util::Level::debug)` in `main` shows those lines on the standard
error stream.

`fe2_cantilever.csv` has one row per run, load step and site (8 rows).

| Column | Meaning | Unit |
|---|---|---|
| `run` | `one_way` or `two_way` | - |
| `step` | load step, 1 or 2 | - |
| `site` | index of the site, 0 or 1 | - |
| `element` | macro element of the site | - |
| `x_m` | position of the site on the axis | m |
| `eps` | macro axial strain at the site | - |
| `kappa_y_1pm`, `kappa_z_1pm` | macro curvatures about local $y$ and $z$ | 1/m |
| `N_MN`, `My_MNm`, `Mz_MNm` | homogenized section forces of the local model | MN, MN·m |
| `N_macro_MN`, `My_macro_MNm`, `Mz_macro_MNm` | macro section forces at the site | MN, MN·m |
| `EA_MN` | homogenized axial stiffness | MN |
| `EIy_MNm2`, `EIz_MNm2` | homogenized bending stiffness about local $y$ and $z$ | MN·m² |

:::{dropdown} Full listing of `examples/fe2_cantilever/main.cpp`
```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
```
:::

{doc}`The FE² column tutorial <fe2-column>` gives a reinforced-concrete column a local model with
concrete that cracks and embedded bars.
