# Solvers

`fall_n` provides a family of analysis drivers, all living in `fall_n::` and
built on a shared PETSc backend. They differ in what equation they solve and
how the external state is advanced, but they share the state discipline
described in {doc}`concepts`: trial state is never committed until a step
converges.

## Choosing a driver

| Driver | Solves | Backend |
|---|---|---|
| `LinearAnalysis` | $K\,u = f$ once | PETSc KSP |
| `NonlinearAnalysis` | $R(u) = f_{\text{int}}(u) - f_{\text{ext}} = 0$ | PETSc SNES (Newton) |
| `DynamicAnalysis` | $M\ddot u + C\dot u + f_{\text{int}}(u) = f_{\text{ext}}(t)$ | Newmark + SNES per step |
| `ArcLengthSolver` | $(u,\lambda)$ on the equilibrium path past a limit point | bordered Newton |
| `RegularizedNewtonContinuation` | hard $R(u)=0$ with a near-singular tangent | Levenberg–Marquardt |
| `TaoEnergyContinuation` | $\min_u \Pi(u)$ (incremental energy) | PETSc TAO trust region |

## Linear and nonlinear statics

`LinearAnalysis` assembles once and calls `solve()`.

`NonlinearAnalysis` drives Newton through PETSc SNES:

```cpp
fall_n::NonlinearAnalysis<MaterialPolicy, continuum::SmallStrain, ndofs> nl{&model};
nl.setup();
bool ok = nl.solve_incremental(/*num_steps=*/20, /*max_bisections=*/8, scheme);
```

- `solve()` performs a single solve of the current state.
- `solve_incremental(num_steps, max_bisections, scheme)` walks the load
  parameter $p \in [0,1]$ in `num_steps` increments; a diverged increment is
  bisected up to `max_bisections` times before failing.
- `begin_incremental(...)` / step-wise driving is available for callers (such
  as the continuation drivers) that own the outer loop.

### Solver profiles

Rather than mutating PETSc's global options database, `NonlinearAnalysis`
takes a list of typed `NonlinearSolveProfile`s
(`set_solve_profiles(...)`). Each attempt configures the SNES/KSP/PC from a
profile (SNES type, line search, tolerances, factor solver), and the driver
tries them in order until one is accepted. This keeps solver configuration
local and reproducible; no global `PetscOptionsSetValue` is used in the
library hot path.

## Dynamics

`DynamicAnalysis` integrates the second-order equation of motion with
Newmark, solving a nonlinear system per time step:

```cpp
fall_n::DynamicAnalysis<MaterialPolicy, KinematicPolicy, 3, ElemPolicy> dyn{&model};
dyn.set_density(2.4e-3);
dyn.set_rayleigh_damping(alpha_M, beta_K);   // or (omega1, omega2, xi)
dyn.setup();
bool ok = dyn.solve(/*t_final=*/1.0, /*dt=*/5.0e-5);
```

Rayleigh damping can be set directly ($\alpha_M$, $\beta_K$) or from two
target frequencies and a damping ratio. Ground-motion excitation is wired
through the influence vector (`setup_ground_motion_influence`).

## Continuation for hard problems

Softening reinforced-concrete responses have limit points where plain Newton
stalls. Three continuation strategies address this; the reduced RC-column
validation driver selects among them through `KOBATHE_*` environment
variables (see {doc}`configuration`).

**Arc-length** (`ArcLengthSolver`, and the PETSc bordered mixed-control
kernel) traces $(u, \lambda)$ under a Crisfield constraint, crossing load
limit points that displacement or load control cannot.

**Regularized Newton / Levenberg–Marquardt**
(`RegularizedNewtonContinuation`) solves $(K + \mu I)\,\delta u = -R$ with an
adaptive $\mu$: large where the tangent is near-singular at the limit point,
decaying to plain Newton on well-conditioned branches. It also exposes a
secant predictor, an incremental-energy line search, proximal continuation,
and Sherman–Morrison deflation for reversal spikes.

**TAO energy continuation** (`TaoEnergyContinuation`) minimizes the
incremental energy $\Pi$ with a trust-region method — useful where the
response is $C^1$ enough for a Hessian-based method.

### The bordered load column

The arc-length / bordered corrector needs the load column $\partial R /
\partial\lambda$, computed by finite differences. `control_column_order`
selects the stencil — $1$ (forward, $O(h)$), $2$ (central, $O(h^2)$) or $4$
(5-point central, $O(h^4)$) — at a cost of $1$, $2$ or $4$ extra residual
assemblies per evaluation; the column is rebuilt every corrector evaluation.
`minimum_control_column_step` is the absolute floor on the perturbation. A
higher order gives a more faithful column (and a better tangent predictor) at
proportionally more residual work. See `KOBATHE_ARCLEN_FD_ORDER` in
{doc}`configuration`.

:::{note}
The reduced RC-column driver additionally implements a Newton↔LM state
machine and a cultural-algorithm tuner over the continuation trait vector.
Both are validation instruments, not part of the core solver API; they are
documented in {doc}`configuration` and in the development log.
:::

## Incremental control

Incremental drivers take a *control* object that prescribes how the external
state advances with the load parameter $p$:

| Control | Prescribes |
|---|---|
| `LoadControl` | scales the external force by $p$ |
| `DisplacementControl` | scales imposed displacements by $p$ |
| `ArcLengthControl` | arc-length constraint (cylindrical/spherical) |
| `CustomControl` / `make_control(f)` | an arbitrary lambda `(p, f_full, f_ext, model) -> void` |

`make_control` is the general escape hatch: it wraps a callable so a driver
can prescribe a bespoke loading protocol (for example a cyclic drift history)
without a new control class.
