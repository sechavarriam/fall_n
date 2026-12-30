# fall_n::solve

`fall_n::solve` holds what drives the analyses: the requested steps and control laws, the named
solver profiles, the observers and step directors called after each converged step, the
concepts of the engines that advance one step at a time, viscous damping, the director that
chains analyses, the demand criteria of frame elements, adaptive step control and the
continuation engines (the bordered Newton iteration of `solve::bordered`, a regularized Newton
continuation, energy minimization and the arc-length analysis). It is layer 14 of
the layer table of {doc}`../../dev/style`. The umbrella header `<fall_n/solve.hh>` also includes
`fall_n::Model` and the analyses of the root namespace, which are rendered on {doc}`fall_n`. The solvers are explained
in {doc}`../../explanation/solvers`.

## Steps and control laws

`NonlinearAnalysis` advances a control parameter p from 0 to 1. `Steps` requests the number of
steps and `StepSizing` splits each requested step adaptively. `Start` chooses the displacement
at p = 0: zero, the default, or the displacement that the model holds after the run before, so
that a run continues a preload. A control law maps p to the
load factors and the prescribed displacements of the model: `LoadControl` (every load case at
λ = p, the default), `DisplacementControl` of one or more degrees of freedom, which holds the
accepted load, and `CustomControl` for a callable, built by `make_control`. The first two
take a `bc::LoadCombination` of the cases that they move. `TimeSpan` is the time interval and time step of a run of
`DynamicAnalysis`.

```{doxygenstruct} fall_n::solve::Steps
:members:
```

```{doxygenstruct} fall_n::solve::StepSizing
:members:
```

```{doxygenenum} fall_n::solve::Start
```

```{doxygenconcept} fall_n::solve::Control
```

```{doxygenstruct} fall_n::solve::LoadControl
:members:
```

```{doxygenstruct} fall_n::solve::DisplacementControl
:members:
```

```{doxygenstruct} fall_n::solve::CustomControl
:members:
```

```{doxygenfunction} fall_n::solve::make_control
```

```{doxygenstruct} fall_n::solve::TimeSpan
:members:
```

## Solver profiles

A `Profile` bundles the PETSc SNES method and line search, the tolerances, the KSP and PC
settings and a small-residual acceptance rule of one nonlinear solve attempt
{cite:p}`PETScUsersManual2026`. `NonlinearAnalysis` keeps a list of profiles and writes them
into its SNES one after the other until an attempt is accepted. The first profile is the
primary, and the PETSc options of the user apply on top of it. The default profile is Newton
with backtracking line search and one direct LU solve per iteration. The comment of `Profile`
lists the options prefixes of every solver that the library creates, and
{doc}`../../guides/solver-options` shows how to use them. `Predictor` and `PredictorOptions`
choose the initial guess of an incremental step.

```{doxygenstruct} fall_n::solve::Profile
:members:
```

```{doxygenstruct} fall_n::solve::ResidualAcceptance
:members:
```

```{doxygenenum} fall_n::solve::Method
```

```{doxygenenum} fall_n::solve::LineSearch
```

```{doxygenenum} fall_n::solve::Predictor
```

```{doxygenstruct} fall_n::solve::PredictorOptions
:members:
```

The named profiles are static constructors of `Profile`: `Profile::newton_backtracking()`
(the default), `newton_basic()`, `newton_l2()`, `newton_gmres_asm()` and `newton_gmres_gamg()`, and
`Profile::defaults()` is the list that an analysis uses when it is given none. A profile
writes itself into a SNES or a KSP with `write`, and `assess` decides whether an attempt is
accepted, with the limit `residual_limit` and the predicate `has_factorization`. They are
listed with the members of `Profile` above, and `Acceptance` holds the verdict.

```{doxygenstruct} fall_n::solve::Acceptance
:members:
```

`StepReport`, declared in `<fall_n/solve/StepReport.hh>`, records one requested step of
`NonlinearAnalysis`: the interval, the work it took and its last attempt
(`StepReport::Attempt`). `NonlinearAnalysis::report()` returns it.

```{doxygenstruct} fall_n::solve::StepReport
:members:
```

## Observers and step directors

After each converged step an engine hands a `StepEvent` to its observers and then evaluates its
step director. `Observer` is the virtual base of an observer held by an `ObserverList`, and
`Observers` is a composite fixed at compile time, built by `make_composite_observer`
{cite:p}`Gamma1995_GoFDesignPatterns`. The recorders and exporters of {doc}`io` are observers.
A `StepDirector` returns a `StepVerdict` (proceed, pause or stop). The factories `pause_at`,
`pause_every`, `pause_on`, `stop_on` and `compose` build directors.

```{doxygenstruct} fall_n::solve::StepEvent
:members:
```

```{doxygenclass} fall_n::solve::Observer
:members:
```

```{doxygenclass} fall_n::solve::ObserverList
:members:
```

```{doxygenclass} fall_n::solve::Observers
:members:
```

```{doxygentypedef} fall_n::solve::StepDirector
```

```{doxygenenum} fall_n::solve::StepVerdict
```

```{doxygenfunction} fall_n::solve::pause_at
```

```{doxygenfunction} fall_n::solve::pause_every
```

```{doxygenfunction} fall_n::solve::pause_on
```

```{doxygenfunction} fall_n::solve::stop_on
```

## Engine concepts

`NonlinearAnalysis`, whose time axis is p, and `DynamicAnalysis`, whose time axis is the
physical time t, model the concepts of an engine that advances one step at a time.
`Steppable` is the base, `Checkpointable` adds a copy of the state that a caller can put back,
`TrialControllable` leaves accepted steps as trial states, and the step-size concepts read and
set the size of the next step. `Handoff` is the state that one engine passes to the next.
`CommitRule` says who commits the material state of an accepted step.

```{doxygenconcept} fall_n::solve::Steppable
```

```{doxygenconcept} fall_n::solve::Checkpointable
```

```{doxygenconcept} fall_n::solve::TrialControllable
```

```{doxygenconcept} fall_n::solve::StepSizeControllable
```

```{doxygenstruct} fall_n::solve::Handoff
:members:
```

```{doxygenenum} fall_n::solve::CommitRule
```

```{doxygenenum} fall_n::solve::Notification
```

## Restart file

`set_restart` of an analysis takes a `RestartOptions`, and `resume` goes on from the file
({doc}`../../guides/resume`). The state of the problem has to have a form as bytes.

```{doxygenstruct} fall_n::solve::RestartOptions
:members:
```

```{doxygenconcept} fall_n::solve::ArchivableCheckpoint
```

```{doxygenconcept} fall_n::solve::StateArchiving
```

## Capabilities of a discrete problem

An analysis solves a discrete problem, the map (u, αₙ) ↦ (r, αₙ₊₁, K_T) with its commit, and
asks it only for the operations it uses. Each operation is one concept, declared in
`<fall_n/solve/capabilities.hh>`, so that a problem offers what it can and an analysis states what
it needs. A problem that lacks a capability does not compile with an analysis that asks for it,
and the message names the concept. The operations that deliver a finished operator are named
`assemble_` and the symbol of the operator, in contrast with the `add_` of an element or a term,
which adds into an object that its caller zeroes and assembles.

| Analysis | Capabilities it asks for |
|---|---|
| `LinearAnalysis` | `ResidualAssembling`, `StiffnessAssembling`, `HistoryCommitting`, `LoadScalable` |
| `NonlinearAnalysis`, with load or displacement control | `TangentAssembling`, `StateCheckpointing`, `LoadScalable` |
| `DynamicAnalysis` | `TangentAssembling`, `MassAssembling`, `StateCheckpointing`, `TimeDependent`, optionally `OperatorDamped` or `DampingAssembling` with `StiffnessAssembling`, `MassExcited` and `StateInitializing` |
| `ExplicitAnalysis` | `ResidualAssembling`, `HistoryCommitting`, `MassLumping`, `TimeDependent`, optionally `TangentAssembling` for the estimate of its stability bound and `StateInitializing` |
| `ModalAnalysis` | `StiffnessAssembling`, `MassAssembling`, optionally `TangentAssembling` with `HistoryCommitting` for the modes at the accepted state and `RigidMoving` for the participation factors |
| `BucklingAnalysis` | `ResidualAssembling`, `StiffnessAssembling`, `HistoryCommitting`, `LoadScalable`, and `GeometricAssembling` or `TangentAssembling` |

The analyses of the library are constrained by their rows. `TangentAssembling` includes
`ResidualAssembling`, and `StateCheckpointing` includes `HistoryCommitting`, the state in two
slots. Nothing else is asked of a problem: one with a `setup()` is set up before it is used,
and one with a `dm()` lends it to the PETSc solver. `Model` offers every capability that its
element type allows, and a type written outside the library enters an analysis by offering
the operations of its row. `solve::Backend` below is the forerunner of these concepts.

```{doxygenconcept} fall_n::solve::ResidualAssembling
```

```{doxygenconcept} fall_n::solve::TangentAssembling
```

```{doxygenconcept} fall_n::solve::StiffnessAssembling
```

```{doxygenconcept} fall_n::solve::MassAssembling
```

```{doxygenconcept} fall_n::solve::MassLumping
```

```{doxygenconcept} fall_n::solve::DampingAssembling
```

```{doxygenconcept} fall_n::solve::OperatorDamped
```

```{doxygenconcept} fall_n::solve::MassExcited
```

```{doxygenconcept} fall_n::solve::GeometricAssembling
```

```{doxygenconcept} fall_n::solve::HistoryCommitting
```

```{doxygenconcept} fall_n::solve::StateCheckpointing
```

```{doxygenconcept} fall_n::solve::LoadScalable
```

```{doxygenconcept} fall_n::solve::TimeDependent
```

```{doxygenconcept} fall_n::solve::StateInitializing
```

```{doxygenconcept} fall_n::solve::RigidMoving
```

An analysis whose preconditioner is the algebraic multigrid of PETSc asks its problem for one
more, which no analysis requires.

```{doxygenconcept} fall_n::solve::RigidMotionListing
```

`Stiffness` chooses the stiffness of a modal analysis (`ModalAnalysis::set_stiffness`).

```{doxygenenum} fall_n::solve::Stiffness
```

`GeometricStiffness` chooses where a buckling analysis takes K_σ from
(`BucklingAnalysis::set_geometric_stiffness`).

```{doxygenenum} fall_n::solve::GeometricStiffness
```

### A problem whose type is erased

`solve::Problem`, in `<fall_n/solve/Problem.hh>`, is the handle of a problem whose type the
caller does not know when it compiles: a program that chooses between problems at run time,
or the boundary of an interpreter. It borrows the problem and has the operations of every
capability, with one virtual call each. `offers` tells which of the optional ones, listed by
`solve::Capability`, the problem behind it has. An analysis over the handle asks in its setup
for the ones of its row and throws a `fall_n::Error` of kind `usage` that names the missing
one, where a problem of a concrete type is rejected at compile time.

```cpp
fall_n::Model model{domain, material};
fall_n::solve::Problem problem{model}; // borrows model
fall_n::NonlinearAnalysis<fall_n::solve::Problem> analysis{problem};
if (problem.offers(fall_n::solve::Capability::mass)) {
    // a dynamic analysis of this problem is possible
}
```

```{doxygenclass} fall_n::solve::Problem
:members:
```

```{doxygenenum} fall_n::solve::Capability
```

## Damping

`Damping` is the callable of the physical damping of a model (`Model::set_damping`): it fills
the damping matrix C from the mass matrix M and the initial stiffness K_0, which
`DynamicAnalysis` lends to the model through `solve::assemble_damping`. `Rayleigh` gives C = a₀ M + a₁ K_0, with coefficients
given directly or matched to two frequencies and damping ratios of a `RayleighTarget`
{cite:p}`bathe2014_FiniteElementProcedures`. `mass_proportional`, `stiffness_proportional` and
`none` build the other cases.

```{doxygentypedef} fall_n::solve::Damping
```

```{doxygenstruct} fall_n::solve::Rayleigh
:members:
```

```{doxygenstruct} fall_n::solve::RayleighTarget
:members:
```

## Chaining analyses

`AnalysisDirector` runs a sequence of named phases on one model, such as a static gravity
preload followed by a dynamic run, and passes the `Handoff` of each phase to the next. A phase
is a `PhaseCallback`, optionally guarded by a `PhaseGate`. The run is recorded in a
`DirectorResult` with one `PhaseResult` per phase. The triggers `pause_on_displacement` and
`pause_on_damage` pause a run when a response first exceeds a threshold and record what fired in
a `Trigger`. `find_exceedance` lists the nodes whose displacement exceeds a threshold, and
`inject_dynamic_state` starts another `DynamicAnalysis` from the state of the pause.

```{doxygenclass} fall_n::solve::AnalysisDirector
:members:
```

```{doxygenstruct} fall_n::solve::PhaseResult
:members:
```

```{doxygenstruct} fall_n::solve::DirectorResult
:members:
```

```{doxygenenum} fall_n::solve::PhaseStatus
```

```{doxygenstruct} fall_n::solve::Trigger
:members:
```

```{doxygenfunction} fall_n::solve::pause_on_displacement
```

```{doxygenfunction} fall_n::solve::inject_dynamic_state
```

## Demand criteria

A criterion gives the demand ratio of an element, 1 at the limit. The criteria of the fibers
and of the material points belong to their materials ({doc}`mat`): `PointDemand` gathers the
demand that those criteria gave at the last accepted step, with the name of the governing one
as the trigger label. It reads the points of an element that models `elem::DemandReporting`,
such as a continuum element, a bar or a shell. Behind the handle `fall_n::Element<3>` it reads
the fibers of the sections and the points, whichever the held element has, so the same call
serves a model of any of them. `ElementDemand` and `FiberDemand` hold
the result.

`pause_on_damage` and the observer `io::DamageTracker` ({doc}`io`) take any `ElementCriterion`
of the element type of their model: an object with `name()` and
`evaluate(element, index, u_local)`. Both give it `Model::displacement()` as `u_local`, the
local vector with the prescribed values in it. `FailureCriterion` is the interface of the
criteria of `fall_n::Element<3>`, and `CustomCriterion`, built by `make_damage_criterion`,
wraps a callable behind it, for a measure of a frame element that is not of a point. A
criterion of another element type is a class of the user with those two members, and its
`evaluate` takes that element type itself.

```cpp
using ModelType = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>>;
auto [director, trigger] = solve::pause_on_damage<ModelType>(solve::PointDemand{}, 1.0);
fall_n::io::DamageTracker<ModelType> tracker{solve::PointDemand{}};
```

```{doxygenclass} fall_n::solve::FailureCriterion
:members:
```

```{doxygenclass} fall_n::solve::PointDemand
:members:
```

```{doxygenconcept} fall_n::solve::ElementCriterion
```

```{doxygenstruct} fall_n::solve::ElementDemand
:members:
```

## Adaptive step control

`adapt_steps` advances a checkpointable solver along a prescribed control path and redoes a step
with a shorter increment when a weighted, scaled norm of the increments of three observables
sampled by the caller exceeds its target. It is not an arc-length method: the path stays
prescribed.

```{doxygenfunction} fall_n::solve::adapt_steps(Solver &solver, Sampler &&sampler, AdaptiveOptions settings, Callback &&on_accepted_step)
```

```{doxygenstruct} fall_n::solve::AdaptiveOptions
:members:
```

```{doxygenstruct} fall_n::solve::AdaptiveResult
:members:
```

## Bordered Newton iteration

`solve::bordered::newton` solves r(u, λ) = 0 together with a constraint c(u, λ) = 0 by Newton
iteration on the bordered system, for mixed load and displacement control
{cite:p}`Keller1977_NumericalBifurcationEigenvalue,Govaerts2000_NumericalBifurcations`. The
bordered matrix is an explicit AIJ matrix solved with a KSP, with a line search on a `Merit`
function {cite:p}`Armijo1966_Minimization` and an optional diagonal shift. `bordered::linearize`
builds the `System` of a `NonlinearAnalysis` at a `State`, with the residual and K_T that the
analysis hands to its SNES and the column ∂r/∂λ from finite differences, for a fixed control
value or with the spherical arc-length constraint `ArcSphere` (experimental)
{cite:p}`Crisfield1991_NLFEA_Vol1`.

```{doxygenfunction} fall_n::solve::bordered::newton
```

```{doxygenstruct} fall_n::solve::bordered::NewtonOptions
:members:
```

```{doxygenstruct} fall_n::solve::bordered::NewtonReport
:members:
```

```{doxygenstruct} fall_n::solve::bordered::State
:members:
```

```{doxygenstruct} fall_n::solve::bordered::System
:members:
```

```{doxygenfunction} fall_n::solve::bordered::linearize(Analysis &analysis, const State &state, double target_control_parameter, FdOptions settings)
```

```{doxygenfunction} fall_n::solve::bordered::linearize(Analysis &analysis, const State &state, const ArcSphere &sphere, FdOptions settings)
```

## Continuation engines

`RegularizedNewton` is a natural-parameter continuation that solves each step with a shifted
Newton iteration (K_T + μI) δu = −R, with μ scheduled by a `ShiftSchedule` (`LevenbergMarquardt`
or `NoShift`) and an optional `Deflation` (`PowerDeflation`)
{cite:p}`Levenberg1944_LeastSquares,Marquardt1963_Algorithm,KelleyKeyes1998_PseudoTransient`. It
works over a `Backend`, such as `AnalysisAdapter` for a `NonlinearAnalysis`. `EnergyMinimizer`
solves each step as the minimum of the incremental potential Π with PETSc TAO, with R = ∇Π and
K_T = ∇²Π, over an `EnergyBackend` such as `EnergyAdapter`
{cite:p}`OrtizStainier1999_VariationalUpdates,ConnGouldToint2000_TrustRegion`. Both record a step
in a `ContinuationReport` and do not read the PETSc options database. `ArcLength` is an analysis
that traces an equilibrium path through limit points and snap-back under a proportional load
{cite:p}`Crisfield1991_NLFEA_Vol1,Riks1979_IncrementalSnappingBuckling`.

```{doxygenclass} fall_n::solve::RegularizedNewton
:members:
```

```{doxygenstruct} fall_n::solve::RegularizedOptions
:members:
```

```{doxygenconcept} fall_n::solve::Backend
```

```{doxygenclass} fall_n::solve::AnalysisAdapter
```

```{doxygenstruct} fall_n::solve::ContinuationReport
:members:
```

```{doxygenclass} fall_n::solve::EnergyMinimizer
:members:
```

```{doxygenstruct} fall_n::solve::EnergyOptions
:members:
```

```{doxygenclass} fall_n::solve::ArcLength
:members:
```

```{doxygenstruct} fall_n::solve::ArcReport
:members:
```

```{doxygenenum} fall_n::solve::ArcConstraint
```
