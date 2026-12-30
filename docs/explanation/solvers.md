# Solvers

fall_n solves a model with one of its analyses and, for problems that plain Newton cannot
cross, with continuation kernels that reuse the assembly of the nonlinear analysis. All of them
run on PETSc {cite:p}`PETScUsersManual2026` and follow the state discipline of {doc}`state`: no
trial state reaches the committed history until a step is accepted.

| Engine | Solves | PETSc object |
|---|---|---|
| `fall_n::LinearAnalysis` | K u = f once | KSP, direct LU by default |
| `fall_n::NonlinearAnalysis` | R(u) = f_int(u) − f_ext = 0 | SNES |
| `fall_n::DynamicAnalysis` | M ü + C u̇ + f_int(u) = f_ext(t) − Σ M ĝ a_g(t) | TS with the second-order interface |
| `fall_n::ExplicitAnalysis` | M_L ü + f_int(u) = f_ext(t), with the lumped mass M_L | none: vectors only |
| `fall_n::ModalAnalysis` | K φ = ω² M φ, the modes of lowest frequency | EPS of SLEPc, shifted and inverted at 0 |
| `fall_n::BucklingAnalysis` | (K + λ K_σ) φ = 0, the smallest load factors | KSP for the reference load, EPS of SLEPc |
| `fall_n::solve::ArcLength` | r(u, λ) = 0 along its path, in steps of a given arc length | KSP, direct LU by default |
| `fall_n::solve::bordered::newton` | r(u, λ) = 0 together with a constraint c(u, λ) = 0 | AIJ matrix and KSP |
| `fall_n::solve::RegularizedNewton` | (K_T + μI) δu = −R at each control value | KSP, direct LU |
| `fall_n::solve::EnergyMinimizer` | argmin Π at each control value | TAO |

The settings of each solver are values, and the options of the user apply on top of the first
of them. {doc}`../guides/solver-options` lists the PETSc options, the prefixes and the rules.

The analyses solve a discrete problem, and a `Model` is the one that the library
provides. Each analysis is a template of its problem, constrained by the capabilities that it
uses: the operations with which a problem assembles its residual, its tangent stiffness, its
mass, and keeps its state in two slots ({doc}`../reference/api/solve`). An analysis names no
element, node or pattern, so a type that offers those operations is solved as a model is,
without a mesh or a DM. `solve::Problem` is the handle of a problem whose type is not known
at compile time, with one virtual call per operation; decision record
{doc}`../adr/0025-an-analysis-asks-its-problem-for-capabilities` gives the reasons.
{doc}`../guides/add-problem` writes a problem of its own and {doc}`../guides/add-analysis` an
analysis.

## Linear analysis

`LinearAnalysis` assembles the stiffness K and the load vector once and solves on the free
degrees of freedom. The PETSc section removes the constrained degrees of freedom from the
global vectors, so with u_c the prescribed values the system is

$$
K_{ff}\,u_f = f_f - K_{fc}\,u_c ,
$$

and the term K_fc u_c is the internal force of the elements at the field that holds only the
prescribed values {cite:p}`bathe2014_FiniteElementProcedures`. Nonzero prescribed displacements
are therefore imposed. The analysis takes the right-hand side from the residual of its problem
at zero unknowns, r(0) = f_int(u_c) − f_ext, so the external force is the one of the model: its
load cases at their load factors and its actions in time at the time that it holds. The KSP starts with the linear part of the default profile, one direct
LU factorization (KSPPREONLY with PCLU), and then reads the PETSc options. A converged solve
is committed in the model (`Model::commit`): the solution with the prescribed values becomes
`Model::displacement()`, and the elements commit their history at it, which does nothing for a
law without memory. With `set_commit_rule(solve::CommitRule::manual)` the solution stays as
the trial displacement of the model ({doc}`state`). The strains are those of the displacement
when a reader asks for them. The example `cube_linear`
compares the solution of a block in uniaxial tension with the exact one.

## Nonlinear static analysis

`NonlinearAnalysis` solves

$$
R(u) = f_\text{int}(u) - f_\text{ext} = 0 ,
\qquad K_T(u) = \frac{\partial R}{\partial u} ,
$$

both assembled element by element {cite:p}`Crisfield1991_NLFEA_Vol1`. Each element computes its
internal force from the stress σ of its material points and its tangent from the material
tangent D, which an inelastic law gives as its algorithmic consistent tangent
{cite:p}`SimoTaylor1985_ConsistentTangent`. Hooks add coupling terms to R and K_T, such as the
penalty ties of embedded bars.

### Solver profiles

A `solve::Profile` is a named bundle of the settings of one attempt: the method (a
`solve::Method`, from Newton with a line search to trust-region, dogleg, quasi-Newton,
nonlinear GMRES, nonlinear conjugate gradient, Anderson and Richardson), the line search (a
`solve::LineSearch`), the tolerances, the KSP and PC and their tuning, and a rule that may
accept a diverged attempt with a small residual. The analysis keeps a list of profiles and
writes them into its SNES one after the other, one per attempt, until an attempt is accepted.

- The default list holds one profile, Newton with a backtracking line search
  {cite:p}`Armijo1966_Minimization,NocedalWright2006_NumericalOptimization` and one direct LU
  solve per iteration, with rtol = 10⁻⁸, atol = 10⁻¹⁰, a step tolerance of 10⁻¹² and at most 100
  iterations. `solve::Profile::newton_backtracking()` builds it, `newton_basic()`,
  `newton_l2()`, `newton_gmres_asm()` and `newton_gmres_gamg()` build four variants, and any
  other profile is written as a `solve::Profile` aggregate.
- The first profile of the list is the primary. The PETSc options of the user apply on top of
  it, and the later profiles, the fallbacks, are written without them.
- An attempt is accepted when its residual meets rtol or atol, or when the
  `solve::ResidualAcceptance` of its profile admits it. That rule is off by default. A step that
  it accepts is committed like a converged one and reported with `solve::StepReport::by_residual`.
- SNES also stops, with a positive reason, when a step is small next to the solution. A trust
  region that shrinks until nothing moves ends that way far from equilibrium, so the attempt
  counts as failed unless the rule admits `step_size` and the residual is within its limit.
  `DynamicAnalysis` and the local models of `fe2` read that stop in the same way. The local
  models have no such rule, and a solve that ends so fails.

`NonlinearAnalysis::solve()` takes the whole load in one step from u = 0.

### Incremental stepping

The incremental path advances a control parameter p from 0 to 1 in requested steps,
`solve::Steps{.count, .max_bisections}`. A control law sets the external force and the
prescribed values for each p, and SNES solves R(u) = 0 from the previous accepted u. A
sub-increment whose profiles all fail is undone and split at its midpoint, recursively, up to
`max_bisections` levels (4 by default). With a `solve::StepSizing` set by
`set_step_sizing`, a requested step is split into sub-increments of a size Δp that grows by
`grow_factor` after easy steps and shrinks by `cut_factor` after a failure, at most `max_cuts`
times per requested step. A requested step that still fails is undone as a whole, and the run
stops. {doc}`state` describes the rollback.

`solve_incremental(steps, control)` runs the whole path. `begin_incremental(steps, control)`
followed by `step()`, `step_until(p)` or `step_n(n)` advances it one step at a time, and a
`solve::StepDirector` may pause or stop the run after any converged step. A run starts from
u = 0 on the free degrees of freedom. A third argument `solve::Start::converged` starts it
instead from the displacement that the model holds, the last accepted state, so that a run
under a second control law continues a preload from its equilibrium. The committed material
state carries over either way. An optional
predictor (`solve::PredictorOptions`) starts each attempt from a secant extrapolation of the
last accepted states or from one linearized solve at the target load
{cite:p}`Crisfield1991_NLFEA_Vol1`.

After each requested step `report()` returns a `solve::StepReport`: the interval,
the accepted sub-increments, the deepest bisection, the SNES iterations, the failures, the
attempts and the settings of the last attempt. The SNES, line search, KSP and PC types and the
SNES tolerances of that attempt are read back from PETSc, so the report shows what ran, with
the options of the user included.

### Controls

A control law models `solve::Control`. Its `apply(p, model)` sets the load factors and the
prescribed values of the model for the pseudo-time p. A model keeps its loads in load cases,
each a vector f_c with a load factor λ_c, and its residual is r = f_int − Σ λ_c f_c
(`Model::assemble_residual`). The load factors are part of the state of the model: the law
writes the trial ones (`Model::set_load_factor`, `Model::set_load_factors`), an accepted step
commits them with the displacement and the history, and a rejected one returns to the
accepted factors ({doc}`state`). The law must be absolute in p, with a state that depends on
p alone, so that a step can be retried from a checkpoint by calling it again.

| Control | At pseudo-time p |
|---|---|
| `solve::LoadControl` (the default) | λ_c = p in every load case |
| `solve::LoadControl{combination}` | λ_c = p · γ_c in each case of the combination. The other cases keep their accepted factor |
| `solve::DisplacementControl` | prescribed value i = p · value_i of each target degree of freedom. The load factors keep their accepted values |
| `solve::DisplacementControl{targets, combination}` | the same prescribed values, and λ_c = p · γ_c in each case of the combination |
| `solve::make_control(callable)` | whatever the callable sets, through `solve::CustomControl` |

### Load cases and combinations

A load added through the model (`Model::add_load`, `Model::apply_surface_traction`,
`Model::add_body_force`, `Model::add_self_weight`) enters its default case.
`Model::load_case(name)` gives the handle of a case with a name, created at the first call,
and the same four operations on the handle add to that case. The self weight takes the
acceleration of gravity and the density of each element, over the volume of a solid, the area
of the section of a bar or of a beam and the thickness of a shell. A
`bc::LoadCombination` is a value, a list of cases with their coefficients γ_c, and it is what
a design code calls a load combination:

```cpp
model.load_case("dead").add_self_weight(0.0, 0.0, -9.81);
model.load_case("dead").apply_surface_traction("slab", 0.0, 0.0, -q_dead);
model.load_case("live").apply_surface_traction("slab", 0.0, 0.0, -q_live);
model.load_case("push").add_load(roof, h, 0.0, 0.0);

const fall_n::bc::LoadCombination strength{{"dead", 1.2}, {"live", 1.6}};

fall_n::LinearAnalysis linear{model};
linear.solve(strength); // 1.2 D + 1.6 L and nothing else
```

`LinearAnalysis::solve(combination)` solves the model under the combination alone, with every
other case at 0, and `LinearAnalysis::solve()` under every case at 1. A control law with a
combination moves the cases that it names and holds the others at their accepted factor, so
a staged analysis sustains the load of an earlier stage without a law of its own.
`LinearAnalysis::keep_stiffness(true)` keeps the factorized stiffness between solves, so a
list of combinations costs one factorization. The staged analysis reads:

```cpp
fall_n::NonlinearAnalysis analysis{model};
analysis.solve_incremental({.count = 10}, // dead grows from 0 to 1
                           fall_n::solve::LoadControl{{{"dead", 1.0}}});
analysis.solve_incremental({.count = 50}, // push grows, dead stays at 1
                           fall_n::solve::LoadControl{{{"push", 1.0}}},
                           fall_n::solve::Start::converged);
```

The empty name is the default case, so `bc::LoadCombination{{"", 0.5}}` names the loads added
through the model itself.

A degree of freedom that `DisplacementControl` or a custom law moves must be fixed or prescribed
before `Model::setup()`, since the law changes values and not the section of the DMPlex.
A path along which the load falls has no law λ(p) known beforehand. `solve::ArcLength`, below,
takes λ as an unknown. The example `rc_column_cyclic` raises the axial load of a column under
load control in a first run, then drives the column from that equilibrium with a custom law that
holds the whole load (λ = 1) and follows a lateral displacement protocol:

```{literalinclude} ../../examples/rc_column_cyclic/main.cpp
:language: cpp
:start-at: // Second run, from the preloaded equilibrium
:end-before: for (int step = 1; step <= lateral_steps && converged; ++step) {
:dedent: 4
```

## Dynamic analysis

`DynamicAnalysis` integrates the semi-discrete equation of motion for the displacement u
relative to a moving base,

$$
M\ddot u + C\dot u + f_\text{int}(u) = f_\text{ext}(t) - \sum_\text{dir} M\,\hat g_\text{dir}\,a_{g,\text{dir}}(t) ,
$$

through the second-order interface of PETSc TS, whose Jacobian is J = K_T(u) + v C + a M with
the shifts v = ∂u̇/∂u and a = ∂ü/∂u that the integrator supplies
{cite:p}`PETScUsersManual2026`. f_int and K_T come from the elements, so their material and
kinematic nonlinearity enter unchanged.

The analysis starts from the initial state of its problem: the initial conditions of the
pattern of a model (`Model::initial_state`), or zero, unless the program gave it a
displacement or a velocity (`set_initial_displacement`, `set_initial_velocity`).

The actions are of the model. At every evaluation the analysis sets the time of the model
(`Model::set_time`) and takes its residual f_int(u) − f_ext(t) + Σ a_g(t) M ĝ
(`Model::assemble_residual`), to which it adds M ü and C u̇. The external force is the loads of
the model at the load factor that it holds, which is 0 for a model that no static analysis
loaded and the accepted level after one, plus the forces of its `bc::Pattern`
(`Model::set_pattern`) or of its force function. The time of the actions is part of the state
of the model, so a step is committed with the prescribed values of its own time
({doc}`state`).

The integrator is TSALPHA2, the generalized-α method of Chung and Hulbert for second-order
systems. With the spectral radius ρ∞ = 1 of the PETSc default, α_m = α_f = γ = 1/2 and β = 1/4,
which is the trapezoidal rule (the average-acceleration Newmark method), second order and
without numerical dissipation {cite:p}`Hughes2000_FEMlinearStaticDynamic`. `set_integrator` or
`-ts_type` select another TS type, and only second-order types work. The test `solve.time_order`
checks the discrete solution of a linear oscillator against the closed form of the trapezoidal
rule: second order in Δt, a period that grows by (ω Δt)²/12 and an energy conserved step by step.

M is assembled once in `setup()`. The damping is of the model (`Model::set_damping`): a
`solve::Damping` builds C once from M and the initial stiffness K_0, which the analysis lends
to the model so that neither is assembled twice. Rayleigh damping, `solve::Rayleigh{.alpha_M, .beta_K}` or
`solve::Rayleigh::modal({.omega1, .omega2, .ratio})` from two frequencies and a ratio, gives
C = a₀ M + a₁ K_0 {cite:p}`bathe2014_FiniteElementProcedures`. The factories
`mass_proportional`, `stiffness_proportional` and `none` build the other cases. K_0 is the
stiffness of the virgin material at u = 0, so a gravity preload committed before `setup()`
changes neither K_0 nor C.

A prescribed degree of freedom that moves drives the others with its stiffness, its inertia and
its damping: the residual has M_fc ü_D + C_fc u̇_D, with the blocks of the elements that couple
the unknowns with the prescribed degrees of freedom. `bc::Prescribed` can give u̇_D and ü_D with
the displacement, and the model derives by central differences, with the time step of the
analysis, the ones that are missing. This is the way to move each support by its own record.
The test `solve.support_motion` moves the base of a bar by an imposed displacement and by the
equivalent base excitation, and the two solutions agree to second order in the time step.

Ground motion enters as uniform base excitations of the `bc::Pattern` of the model, one
acceleration record `a_g(t)` per direction. The load takes the whole row of the mass, with the
coupling M_fc ĝ_c between the unknowns and the supports, which move with the base; a lumped mass
has none. The model builds the influence vector M ĝ_dir of
each from the M that the analysis lends it in `setup()`. The readers of
accelerogram files are in {doc}`../reference/formats`. One profile of the list is active at a
time and is written into the SNES of the TS. `solve(span)` runs a whole `solve::TimeSpan`, and
`step()`, `step_until(t)` and `step_n(n)` advance one step at a time. The test
`solve.dynamic_response` checks free vibration, Rayleigh decay, ground-motion pulses in one and
two directions, forced vibration and plasticity under dynamic loading.

A step whose Newton iteration does not converge, or whose trial state leaves the domain of a
material, is tried again as in a static analysis. The profiles after the active one run in their
order over the same Δt. When all fail, the failure callback sees the failed iterate as the trial
displacement of the model, the model returns to the start of the step, and the step is split in
two halves with the same treatment, up to `set_max_bisections(levels)` levels, 4 by default.
The materials commit at the end of each half, and the observers hear of the requested instants
alone, so the records keep their uniform Δt. `step()` and `solve()` return false for a step that
still fails, with the analysis and the model at its start, and `report()` tells the attempts and
the halves:

```cpp
dynamics.set_profiles({newton, line_search});
dynamics.set_max_bisections(6);
if (!dynamics.solve({.end = 20.0, .dt = 0.01})) {
    dynamics.time();     // the last instant that converged
    dynamics.report();   // what was tried after it
}
```

A step tried again starts from the accepted u, u̇ and ü. The generalized-α integrator of PETSc
keeps ü to itself and holds the one of the failed iterate after a failure, so the analysis keeps
its own and hands it over through the predictor of the integrator. The test
`solve.dynamic_failure` compares each path with the direct one bit by bit.

### Explicit integration

`ExplicitAnalysis` integrates the equation of motion without damping by the central
difference method with a lumped mass {cite:p}`Hughes2000_FEMlinearStaticDynamic`. One step from
(u_n, u̇_n, ü_n) is

$$
\dot u_{n+1/2} = \dot u_n + \tfrac{\Delta t}{2}\,\ddot u_n, \qquad
u_{n+1} = u_n + \Delta t\,\dot u_{n+1/2}, \qquad
\ddot u_{n+1} = -M_L^{-1}\,r(u_{n+1}, t_{n+1}), \qquad
\dot u_{n+1} = \dot u_{n+1/2} + \tfrac{\Delta t}{2}\,\ddot u_{n+1} ,
$$

with r = f_int − f_ext the residual of the model at the time of its actions. A step costs one
evaluation of the residual and a few vector operations, and no matrix is assembled or
factorized. The method is second-order accurate and conditionally stable: the step size must
stay below Δt_cr = 2/ω_max, with ω_max the largest natural frequency of the discrete model,
which for a wave of speed c on cells of size h is of the order of h/c. The program chooses
Δt, and `critical_time_step()` estimates the bound by the power iteration on the tangent
stiffness. A step above the bound makes the solution grow without limit, and `step()` returns
false at the first value that is not finite.

The lumped mass M_L has one positive entry per unknown and comes from the elements
(`Model::lumped_mass`, capability `elem::MassLumping`). A continuum element and a bar lump by
the row sums of their consistent mass where every one is positive, and by the diagonal of that
matrix scaled to keep the mass of each direction otherwise, as on a serendipity cell or a
quadratic simplex. A base excitation acts on that mass, and since it is diagonal an imposed
motion drives the unknowns with the stiffness alone. A beam lumps ρ A L on the
translations of each node and the rotary inertia ρ I L of its section on the rotations, and a
shell m_a and m_a t²/12. Their step size is governed by the shear stiffness, which makes the
bound of a slender beam or of a thin shell much smaller than the time of a wave across an
element. `Model::set_rotary_inertia(elem::RotaryInertia::scaled)` gives the rotations a larger
inertia and the step of an axial or a membrane wave. The enriched unknowns of a crack take a share
of the mass of the cut cells, so the bound does not vanish with the size of a cut
({doc}`elements`). A model with a damping set, or with an unknown without mass, is rejected in
`setup()`. The test
`solve.explicit_analysis` checks a mode of a chain against the discrete solution of the method,
the stability bound, and a step load on an elastic bar at the Courant number 1, where the front
moves one cell per step and the velocity behind it is P/(ρ c A). The test
`solve.explicit_elements` checks the first mode of a plate of shells and a cracked column.

## Modal analysis

`ModalAnalysis` finds the n modes of lowest frequency of

$$
K\,\varphi = \omega^2 M\,\varphi
$$

with the Krylov-Schur method of SLEPc {cite:p}`HernandezRomanVidal2005_SLEPc` on the shifted and
inverted problem, which takes one direct factorization of K. Each shape has unit modal mass,
φᵀ M φ = 1. SLEPc is an optional dependency ({doc}`../guides/install`).

The stiffness is that of the unloaded structure, K. With
`set_stiffness(solve::Stiffness::tangent)` it is K_T at the accepted state of the model, so the
periods of a structure are found again after a gravity preload or after an earthquake, and
their ratio to the first ones measures the damage. A tangent that is not symmetric is
rejected. A negative ω² shows a state past its limit point, unstable in the shape of that
mode.

The participation factor of a mode for the motion of the base along an axis is
Γ = φᵀ M ĝ, with ĝ the unit rigid translation of the model (`Model::rigid_translation`), and
its effective mass is Γ². The effective masses of all the modes add up to `total_mass(axis)`,
the mass that the unknowns carry, so the share of the modes that were found says whether
they are enough, for instance for the 90 % that design codes ask for:

```cpp
fall_n::ModalAnalysis modal{model};
modal.solve(12);
double carried = 0.0;
for (int k = 0; k < modal.num_modes(); ++k) {
    carried += modal.effective_mass(k, 0); // motion along x
}
const bool enough = carried >= 0.9 * modal.total_mass(0);
```

The mass of the supports is not in `total_mass`. A structure without supports has a singular
K, and the option `-modal_eps_target` with a small negative value moves the shift away from
zero. The test `solve.modal_analysis` compares the modes with a closed form and with a dense
solver, and checks the sum of the effective masses and the six rigid modes of a free box.

## Linearized buckling

`BucklingAnalysis` finds the factors λ that take a combination of loads to the loss of
stability of the elastic structure,

$$
(K + \lambda K_\sigma)\,\varphi = 0
$$

`solve(n, combination)` solves the combination with a `LinearAnalysis`, assembles the geometric
stiffness K_σ of the stress of that solution and finds the n smallest positive factors with
SLEPc. The accepted state of the model does not change, so a list of design combinations is
gone through with one analysis:

```cpp
fall_n::BucklingAnalysis buckling{model};
buckling.solve(3, fall_n::bc::LoadCombination{{"dead", 1.2}, {"live", 1.6}});
const double lambda = buckling.critical_factor(0); // the combination buckles at λ times it
```

K_σ comes from the elements (capability `elem::GeometricAssembling`), by the linear stress
σ = D₀ B₀ u on the reference configuration {cite:p}`bathe2014_FiniteElementProcedures`. It is
proportional to the load, so the factors scale with its inverse, and it does not depend on the
kinematics of the element: a model of elements with linear kinematics gives its buckling load
too, although it cannot follow the structure after it. The continuum, the bar, the two-node
beam and the MITC shells give it. The curved `elem::TimoshenkoBeam` and `xfem::Continuum` do
not, and a type-erased model that holds one is rejected with a usage error, since a share
left out would raise the factor.

With `set_geometric_stiffness(solve::GeometricStiffness::difference)` the analysis takes
K_T(u) − K_T(0) in its place, which any problem with a tangent stiffness gives. That difference
also holds the stiffness of the initial displacements and the change of the material. With a
small reference load its factors differ from the ones above by the order of the strain at
buckling, 0.08 % in the slender column of the test, and a large reference load adds terms of
higher order. Under `kin::shell::Corotational` it carries the membrane stiffness without a
sign of that formulation ({doc}`limitations`), and its factors are wrong.

The factors belong to a perfect elastic structure. A real one, with imperfections and with a
material that yields or cracks, fails below them, and a `NonlinearAnalysis` with nonlinear
kinematics follows it. The test `solve.buckling_analysis` compares columns of beams and of
solid cells with the load of Euler, corrected for the shear flexibility, and a simply
supported plate of shells with 4 π² D/b².

`solve::AnalysisDirector` chains analyses on one model, for instance a static gravity preload
followed by a dynamic run, and passes the state of each analysis to the next through a
`solve::Handoff`.

## Continuation

A softening reinforced-concrete response has limit points where the tangent is singular and
plain Newton under load control stalls. An analysis and three kernels address it. The
arc-length analysis, the regularized Newton kernel and the energy minimizer commit converged
steps only and roll the others back. The bordered Newton kernel returns its report and leaves
the commit to its caller.

### Arc-length analysis

`solve::ArcLength` traces the path of r(u, λ) = f_int(u) − λ f − f₀ = 0, with f the loads that λ
scales and f₀ the actions that stay as they are. It advances in the length of the path, as a
dynamic analysis advances in time, and solves for u and λ together. The path can then go through
a limit point, where the load falls, and through a snap-back, where the displacement under the
load falls too.

```cpp
fall_n::NonlinearAnalysis gravity{model};
gravity.solve_incremental({.count = 5}, fall_n::solve::LoadControl{{{"dead", 1.0}}});

fall_n::solve::ArcLength push{model};
push.set_combination({{"push", 1.0}}); // λ scales "push", and "dead" stays at 1
push.set_arc_length(0.002);
push.set_observer(recorder);
push.solve(80);                        // through the peak and down the other side
```

The length of an increment (Δu, Δλ) is measured in ‖Δu‖² + ψ² ‖f‖² Δλ². The weight ψ is 0 by
default, the cylindrical form, which measures displacements alone and does not depend on the
unit of force. A step starts along the tangent of the path, in the direction of the step before,
and `reverse()` turns it around. Each correction solves K_T δu_r = −r and K_T δu_f = f with one
factorization and sets δu = δu_r + δλ δu_f, with δλ from the constraint of
`solve::ArcConstraint`: the sphere of {cite:t}`Crisfield1991_NLFEA_Vol1`, the default, with the
root that keeps the smaller angle to the increment, or the plane of
{cite:t}`Riks1979_IncrementalSnappingBuckling`, updated after each correction. An iterate is
accepted when it fulfills the constraint and its residual is below the tolerance.

A step that fails follows the protocol of the other analyses ({doc}`state`): the failure callback
sees the failed iterate, the step is split in halves of its length, and a step that still fails
is undone as a whole, with `step()` returning false. The analysis takes its load factor from the
accepted state of its problem at every step, so it goes on from where another analysis left the
model. It asks for the tangent, the checkpoint and the load factor of the problem and for
nothing else, so it also traces the path of a problem without a mesh.

The test `solve.arc_length` follows the closed form of a shallow arch of two bars through its two
limit points and back, and a snap-back of the same arch under a soft column. The tangent must be
regular at an accepted state, so an analysis cannot start exactly at a limit point, and at a
bifurcation it stays on its branch.

### Bordered Newton

`solve::bordered::newton` solves r(u, λ) = 0 and a scalar constraint c(u, λ) = 0 by Newton
iteration on the bordered system

$$
\begin{bmatrix} K_T & \partial r/\partial\lambda \\ (\partial c/\partial u)^\mathsf{T} & \partial c/\partial\lambda \end{bmatrix}
\begin{bmatrix} \Delta u \\ \Delta\lambda \end{bmatrix}
= - \begin{bmatrix} r \\ c \end{bmatrix} ,
$$

assembled as one AIJ matrix and solved with one KSP
{cite:p}`Keller1977_NumericalBifurcationEigenvalue,Govaerts2000_NumericalBifurcations`. The
bordered matrix stays regular at a limit point where K_T is singular. A line search accepts the
first step fraction α that satisfies the Armijo condition on the merit ‖r‖² + c²
{cite:p}`Armijo1966_Minimization`, and an optional diagonal shift of K_T in the manner of
Levenberg and Marquardt keeps the system solvable
{cite:p}`Levenberg1944_LeastSquares,Marquardt1963_Algorithm`.

`solve::bordered::linearize` builds the blocks from a `NonlinearAnalysis`: r and K_T from the
assembly that the analysis hands to SNES, and the column ∂r/∂λ from finite differences of the
residual in the control parameter, of order 1, 2 (the default) or 4. Each residual is evaluated
from the committed material state. With the fixed-control constraint c = λ − λ_target the
iteration is the plain Newton iteration of the control law. With the spherical constraint it is
an arc-length method, experimental. The test `solve.bordered_newton` traces an arc-length path
through a limit point and checks the sufficient-decrease line search.

### Regularized Newton

`solve::RegularizedNewton` is a natural-parameter continuation that solves each step with
(K_T + μI) δu = −R. An iteration is accepted when ‖R‖₂ decreases, and then μ relaxes, otherwise
μ grows up to μ_max = `shift_cap` ‖diag K_T‖₂. The schedule `solve::LevenbergMarquardt` scales μ
by constant factors {cite:p}`Levenberg1944_LeastSquares,Marquardt1963_Algorithm,More1978_LevenbergMarquardt`,
and `solve::NoShift` gives plain Newton. A positive μ makes a near-singular K_T solvable, and
μ → 0 on well-conditioned branches recovers the Newton step. The shifted step is a linearized
backward Euler step of the gradient flow u′ = −R with pseudo-time step 1/μ, the pseudo-transient
continuation of {cite:t}`KelleyKeyes1998_PseudoTransient`.

Options add a secant predictor, an energy line search over a backend that reports the
incremental potential, and a proximal pass that selects the branch by continuity. A deflation
(`solve::PowerDeflation`) repels the iterate from registered roots with a rank-one
Sherman–Morrison update {cite:p}`GolubVanLoan2013_MatrixComputations`. The kernel works on a
`solve::Backend`, and `solve::AnalysisAdapter` adapts a `NonlinearAnalysis` to it. A step that
stalls is still committed when its residual ends below `accept_atol` (10⁻⁵ by default, against
`atol` = 10⁻⁶), and its report does not tell it apart from a converged step.

### Energy minimization

`solve::EnergyMinimizer` solves each step as the minimization of the incremental potential Π,
with R = ∇Π and K_T = ∇²Π, through PETSc TAO. The default method is the bounded Newton
trust-region method `bntr`, run without bounds, with the gradient tolerances
gatol = grtol = 10⁻⁸ {cite:p}`ConnGouldToint2000_TrustRegion,PETScUsersManual2026`. At a load
reversal a softening law gives R(u) = 0 several solutions. A trust-region minimizer descends Π
to a local minimizer and so selects a stable branch, where a Newton step can land on a saddle.
`solve::EnergyAdapter` integrates Π from the residual with a three-point Gauss rule along the
segment between two states, which is the potential difference for variational constitutive
updates {cite:p}`OrtizStainier1999_VariationalUpdates,Miehe2002_IncrementalVariational`. A step
is committed when ‖R‖₂ ≤ `accept_atol` (10⁻⁶ by default) after TAO returns, whatever the stop
reason of TAO. The test `solve.energy_minimizer` checks that the minimizer reaches a minimum
of a double well and not its maximum. The test `solve.regularized_energy` checks that the energy
line search of the regularized Newton kernel refuses the maximum on which plain
Levenberg–Marquardt lands.

### Adaptive steps along a prescribed path

Besides `solve::StepSizing` of `NonlinearAnalysis`, `solve::adapt_steps` redoes a step with a
shorter increment of p when a weighted, scaled norm of the increments of three observables
that the caller samples (a control quantity, a reaction and an internal quantity) exceeds its
target. It works on any engine that models `solve::Checkpointable`. It is not an arc-length
method: the path stays prescribed.
