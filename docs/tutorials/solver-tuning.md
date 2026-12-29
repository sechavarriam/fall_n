# Tuning a nonlinear solver with the cultural algorithm

This tutorial walks through `examples/solver_tuner/main.cpp`. The program poses a static problem on
which the default options of a nonlinear solver stall, a block of Saint Venant–Kirchhoff material
stretched by a dead load to 2.5 times its length, and lets the cultural algorithm of
`fall_n::optim` search for options of `fall_n::solve::RegularizedNewton` that reach the load in
fewer iterations. Every evaluation of the objective builds and runs a complete analysis from the
unloaded block. The program then checks that the tuned options beat the default ones, that every
path ends at the exact solution and that the search repeats bit for bit with the same seed.

The program works in m, MN and MPa.

## The problem

A cube of edge $a = 1$ m, meshed with 2 × 2 × 2 Hex8 cells, is made of a Saint Venant–Kirchhoff
material with $E = 10$ MPa and $\nu = 0$, under total Lagrangian kinematics. The faces $x = 0$,
$y = 0$ and $z = 0$ are planes of symmetry. A nominal traction $P$ along $z$ acts on the face
$z = a$, with nodal forces computed once on the reference face, so the load is dead.

With $\nu = 0$ the exact solution is a uniform stretch $\lambda$ along $z$, and $P$ is the first
Piola stress of the Green strain $(\lambda^2 - 1)/2$ {cite:p}`BonetWood2008`,

$$
u_x = u_y = 0, \qquad u_z = (\lambda - 1)\, z, \qquad P = \frac{E \lambda (\lambda^2 - 1)}{2} .
$$

The target $\lambda = 2.5$ gives $P = 65.625$ MPa. The field is linear in $z$, so the trilinear
cells contain it, and the computed displacements differ from it only by the tolerance of the
solver.

The response stiffens with $\lambda$. From the unloaded block the Newton step to the target
predicts $\lambda = 1 + P / E \approx 7.6$, where the residual is larger than at the start. The
regularized solver rejects such an iteration and grows its shift $\mu$. With the default options
$\mu$ starts at 0.01 MN/m and stops at $\mu_{max} = 0.1\,\lVert \operatorname{diag} K_T \rVert_2
\approx 2.6$ MN/m, which still lets the step overshoot. The step stalls after 12 rejected
iterations, and the driver of the program halves the load increment and tries again.

## Headers and constants

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa.'
:end-before: 'namespace {'
```

`fall_n/optim.hh` is the umbrella header of `fall_n::optim`, which `fall_n/fall_n.hh` does not
include. The namespace depends on the standard library only and knows no finite-element type, so
the coupling to the analysis lives in the objective that the program writes
({doc}`../reference/api/optim`). `fall_n/solve/RegularizedNewton.hh` holds the solver,
`fall_n/kin/TotalLagrangian.hh` the kinematics and `fall_n/mat/Hyperelastic.hh` the material.

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Options of one path: those of the solver'
```

A path takes the load in equal steps and halves the increment of a step that fails, at most
`max_cutbacks` times, and it stops after `iteration_budget` iterations. `tolerance` bounds the
largest nodal error over the elongation $(\lambda - 1)\,a = 1.5$ m. The comment derives it from
the residual at which a step converges and the smallest eigenvalue of $K_T$ at the end state,
which keep every nodal error below $3.5 \times 10^{-5}$ of the elongation.

## Options and cost of a path

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: '// Options of one path: those of the solver'
:end-before: '// Builds the block, drives it toward the target load'
```

`PathOptions` gathers what the search may change. `fall_n::solve::RegularizedOptions` holds the
options of the solver, among them `shift_cap`, which bounds the shift relative to the stiffness,
$\mu_{max} = $ `shift_cap` $\lVert \operatorname{diag} K_T \rVert_2$ with $K_T$ at the start of the
step. `fall_n::solve::LevenbergMarquardt` is the schedule of the shift: every step starts with
$\mu_0 = $ `start`, an accepted iteration multiplies $\mu$ by `drop` and a rejected one by `grow`,
up to $\mu_{max}$. `num_steps` is the number of equal load steps. Default-constructed, the three
hold the defaults of the library with the whole load in one step ({doc}`../reference/api/solve`).

`Path` records the outcome of one path. Its cost is the number of iterations of every attempt,
failed ones included. A path that stops short of the load costs $1000\,(2 - p_{reached})$ more,
which ranks it below every path that arrives and above the paths that stop earlier.

## The PETSc session

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in {doc}`the first tutorial <first-model>`, the session starts and finalizes PETSc. Every PETSc
object of a path lives in `run_path`, so each evaluation of the objective builds its model and
solver and releases them before the next one.

## The block

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: 'auto [domain, grid] = mesh::make_box'
:end-before: '// begin_incremental installs load control'
:dedent: 4
```

The mesh, the symmetry planes and the traction follow {doc}`the first tutorial <first-model>`.
`fall_n::mat::SvkElastic<3>` is the hyperelastic law of the Saint Venant–Kirchhoff model, the
second Piola–Kirchhoff stress $\mathbf S = \lambda_L \operatorname{tr}(\mathbf E)\,\mathbf I + 2
\mu_L \mathbf E$ of the Green strain $\mathbf E$, with the Lamé constants that
`SaintVenantKirchhoff<3>::from_E_nu` computes from $E$ and $\nu$ ({doc}`../reference/api/mat`).

Built from a domain and a material, a model deduces the small-strain continuum element. A finite
stretch needs the total Lagrangian formulation, so the program names the element type,
`fall_n::elem::Continuum<mat::Solid3D, kin::TotalLagrangian>`, which pairs the Green strain with
the second Piola–Kirchhoff stress on the reference configuration and adds the initial-stress
stiffness to $K_T$ ({doc}`../reference/api/kin`). `apply_surface_traction` integrates the
traction over the faces of the reference configuration once, so the nodal forces keep their
value and direction as the block deforms.

## The solver

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: '// begin_incremental installs load control'
:end-before: '// Equal steps of the load factor p'
:dedent: 4
```

`fall_n::NonlinearAnalysis` assembles the residual $\mathbf r(u, p) = \mathbf f_{int}(u) - p\,
\mathbf f$ and the tangent $K_T$. `begin_incremental` installs its default control law, load
control, with the traction as the reference load $\mathbf f$. The program does not step the
analysis itself. `fall_n::solve::RegularizedNewton` drives it through
`fall_n::solve::AnalysisAdapter`, which forwards the control, the residual, the tangent and the
commit of an accepted step to the analysis.

`RegularizedNewton::advance(p)` applies the control $p$ and iterates

$$
(K_T + \mu \mathbf I)\, \delta u = -\mathbf r
$$

from the last converged state {cite:p}`Levenberg1944_LeastSquares,Marquardt1963_Algorithm`. An
iteration is accepted when $\lVert \mathbf r \rVert_2$ decreases, and $\mu$ then drops. Otherwise
the iterate is kept and $\mu$ grows. A positive $\mu$ shortens the step and, as it grows, turns it
toward $-\mathbf r / \mu$, while $\mu \to 0$ recovers the Newton step. The step converges
when $\lVert \mathbf r \rVert_2$ falls below `atol` or below `rtol` times its value at the start,
and it stops after more than `max_stall` iterations without progress. The solver factors
$K_T + \mu \mathbf I$ with a direct LU and does not read the PETSc options database
({doc}`../explanation/solvers`).

## A path

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: '// Equal steps of the load factor p'
:end-before: 'for (const auto& node : domain.vertices())'
:dedent: 4
```

The loop advances the load factor in equal increments and lands exactly on $p = 1$ at the last
step. `advance` returns a `fall_n::solve::ContinuationReport`. When `converged` is true the step
is committed and becomes the start of the next one. Otherwise the solver commits nothing and
keeps the last converged state, so the loop halves the increment and retries from there.
`num_iter` counts the iterations of the step, converged or not.

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: 'for (const auto& node : domain.vertices())'
:end-at: 'return path;'
:dedent: 4
```

At the end of the path, `io::translation` gives the displacement of every node, which the program
compares with the exact field. The error is the largest difference over all nodes and components,
divided by the elongation $(\lambda - 1)\,a$.

## The search

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: '// Traits → options:'
:end-before: 'int run()'
```

The cultural algorithm maximizes an objective over a box of real numbers, which the library calls
the traits of an individual. `decode` turns five traits into the options of a path, with the
initial shift and `shift_cap` on a logarithmic scale and the number of steps rounded to an
integer.

| Trait | Box | Default of the library |
|---|---|---|
| $\log_{10}$ of the initial shift $\mu_0$ | $[-3, 2]$ | $-2$ ($\mu_0 = 0.01$ MN/m) |
| growth factor of $\mu$ | $[1.5, 10]$ | 4 |
| drop factor of $\mu$ | $[0.05, 0.9]$ | 0.3 |
| $\log_{10}$ of `shift_cap` | $[-2, 1]$ | $-1$ |
| number of equal load steps | $[1, 6]$ | 1 (the whole load) |

`fall_n::optim::BoxSpace` is the box, which holds the defaults. `fall_n::optim::CulturalAlgorithm`
runs the dual-inheritance loop of {cite:t}`Reynolds1994_CulturalAlgorithms`. A population space
proposes and varies children, and a belief space distils the accepted elite into knowledge that
biases them. Its template arguments after the space are the knowledge sources of the belief
space, here `fall_n::optim::NormativeKnowledge`, the interval that the elite spans on each trait,
and `fall_n::optim::SituationalKnowledge`, the fittest individual so far
{cite:p}`ReynoldsPeng2004_KnowledgeSources`. `fall_n::optim::CulturalOptions` sets 12 individuals,
20 generations and the seed, and leaves the other options at their defaults.

`maximize` takes the objective, which receives the traits clamped into the box and returns minus
the cost of the path they decode to. The population model is the default
`fall_n::optim::EvolutionaryProgramming`, a binary tournament and a Gaussian step
{cite:p}`ChungReynolds1998_CAEP`. A run of $G$ generations of $N$ individuals evaluates
$N + G (N - 1)$ objectives, here 232 analyses. The random engine is seeded from the options, so a
run is deterministic for a given seed and a deterministic objective. The result holds the best
individual and the histories of the best fitness, the mean fitness and the best traits per
generation ({doc}`../reference/api/optim`).

## The comparison and the checks

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: '// Default options with the whole load in one step'
:end-before: '// Best and mean cost of each generation'
:dedent: 4
```

The reference is the default solver with its best number of steps. `run` runs the default
options with 1 to 6 equal steps and keeps the cheapest path. It then runs the search twice with
the same seed and runs the best options of the first search once more to report their path.

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: '// Best and mean cost of each generation'
:end-before: 'const auto arrives = '
:dedent: 4
```

The CSV file records, per generation of the first search, the best and mean cost and the options
of the best individual so far.

```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
:start-at: 'const auto arrives = '
:end-before: 'std::println("solver_tuner: SVK cube'
:dedent: 4
```

The program checks three things.

1. **Fewer iterations.** The tuned options reach the load in fewer iterations than the default
   options with their cheapest number of steps.
2. **The exact field.** The path of the default options in one step, their cheapest path and the
   tuned path all reach $p = 1$ with an error of at most $10^{-4}$.
3. **Repeatability.** The second search with the same seed returns the same best traits and the
   same history of the best fitness, compared bit by bit through `std::bit_cast`.

`run` returns 0 when the three checks pass and 1 otherwise, and `main` returns that value.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_solver_tuner
ctest --test-dir build-release -R "^example.solver_tuner$" --output-on-failure
```

CTest runs the program under the name `example.solver_tuner` in `build-release/examples`, where it
writes `solver_tuner.csv`. The executable `build-release/fall_n_example_solver_tuner` also runs on
its own and writes the file to its working directory. The program prints:

```text
solver_tuner: SVK cube stretched to lambda = 2.5 by a dead traction P = 65.625 MPa
                                   iterations  steps  cutbacks  error (tolerance 1e-04)
  default options, whole load              44      4         2  2.52e-08
  default options, best of 1 to 6          20      4         0  2.52e-08
  tuned options                             6      1         0  1.16e-06
  error: largest nodal error / ((lambda - 1) a)
  best traits after 20 generations: mu0 = 100 MN/m, grow = 4.103, drop = 0.1581, shift_cap = 1.348, steps = 1
  second run with seed 271828: same best traits, bit for bit
  wrote solver_tuner.csv
PASSED
```

The default options need 44 iterations and two cutbacks for the whole load, and 20 iterations
in 4 equal steps, their cheapest path. The tuned options take the whole load in one step and 6
iterations. A first shift of the order of the stiffness shortens the first iterations, so that
they do not overshoot, and the fast drop of $\mu$ returns to Newton steps near the solution. The
README of the example explains why $\mu_0$ sits at the edge of the box: the solver clamps $\mu$ to
$\mu_{max}$, about 35 MN/m with the tuned `shift_cap`, before every solve, so every $\mu_0$ above
$\mu_{max}$ gives the same path. The errors, $2.5 \times 10^{-8}$ and $1.2 \times 10^{-6}$, lie
below the bound $3.5 \times 10^{-5}$ that the tolerance comment derives.

The default initial shift is absolute, in the units of the stiffness, while `shift_cap` is
relative to $\lVert \operatorname{diag} K_T \rVert_2$, so the default 0.01 does not scale with the
model. {doc}`The limitations page <../explanation/limitations>` lists this, and
{doc}`the solver-options guide <../guides/solver-options>` recommends choosing `start` from the
stiffness of the model. A step that stalls with its residual between `atol` and `accept_atol` is
also committed, and its report does not tell it apart from a converged step
({doc}`../explanation/solvers`). The tolerance comment takes the residual of a committed step as
at most $2.5 \times 10^{-5}$ MN, which covers such a step, so the comparison with the exact field
still holds.

`solver_tuner.csv` has one row per generation of the first search (20 rows).

| Column | Meaning | Unit |
|---|---|---|
| `generation` | generation, from 1 | - |
| `best_cost` | cost of the best individual so far | iterations |
| `mean_cost` | mean cost of the population of the generation | iterations |
| `shift_start` | initial shift $\mu_0$ of the best individual so far | MN/m |
| `shift_grow` | growth factor of $\mu$ of the best individual so far | - |
| `shift_drop` | drop factor of $\mu$ of the best individual so far | - |
| `shift_cap` | `shift_cap` of the best individual so far | - |
| `num_steps` | number of equal load steps of the best individual so far | - |

The best cost is 7 after the first generation and 6 from the second on, and the mean cost of the
population falls from 31.6 in the first generation to 8.1 in the last.

:::{dropdown} Full listing of `examples/solver_tuner/main.cpp`
```{literalinclude} ../../examples/solver_tuner/main.cpp
:language: cpp
```
:::

{doc}`The cohesive-crack tutorial <cohesive-crack>` drives a softening problem under displacement
control, a notched beam with a cohesive crack.
