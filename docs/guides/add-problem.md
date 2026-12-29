# Solve a discretization of your own

The analyses of fall_n solve a discrete problem, and a `Model` of finite elements is the one
that the library provides. Another discretization enters an analysis as a class that offers the
operations of a problem. It needs no `Domain`, no element and no PETSc `DM`. This guide writes
one, with the meshfree solid of `examples/meshfree_efg`, whose README gives the method and its
checks. {doc}`../explanation/solvers` describes the analyses, {doc}`../explanation/state` the
discipline of the state, and {doc}`../reference/api/solve` documents each concept.

A new kind of element is a smaller step than a new problem, and {doc}`add-element` covers it. A
contribution that is not an element, such as a spring or a tie, is a term of a `Model`
({doc}`add-term`). {doc}`add-analysis` writes the other side, an analysis.

## What an analysis asks for

Each capability is a concept of `include/fall_n/solve/capabilities.hh`.

| Capability | Operations |
|---|---|
| `ResidualAssembling` | `make_vector()`, `assemble_residual(u, r)` |
| `TangentAssembling` | `make_matrix()`, `assemble_K_T(u, K_T)` |
| `StiffnessAssembling` | `make_matrix()`, `assemble_K(K)` |
| `MassAssembling` | `make_matrix()`, `assemble_M(M)` |
| `MassLumping` | `lumped_mass(m)` |
| `HistoryCommitting` | `set_trial(u)`, `commit(u)`, `revert()`, `unknowns(u)` |
| `StateCheckpointing` | `checkpoint_type`, `checkpoint()`, `restore(kept)` |
| `LoadScalable` | `set_load_factor(λ)`, `load_factor()`, `trial_load_factor()`, `reference_force(f)` |
| `TimeDependent` | `set_time(t)` |
| `GeometricAssembling` | `assemble_K_sigma(u, K_σ)` |

| Analysis | Capabilities of its problem |
|---|---|
| `LinearAnalysis` | residual, stiffness, history, load |
| `NonlinearAnalysis` | residual, tangent, history, checkpoint, load |
| `solve::ArcLength` | tangent, checkpoint, load |
| `DynamicAnalysis` | residual, tangent, mass, history, checkpoint, time |
| `ExplicitAnalysis` | residual, lumped mass, history, time |
| `ModalAnalysis` | stiffness, mass |
| `BucklingAnalysis` | residual, stiffness, history, load, and the geometric stiffness or the tangent |

A problem that lacks an operation does not compile with the analysis, and the message names the
concept. Assert the concepts after the class, so that a missing member shows there:

```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
:start-at: static_assert(solve::ResidualAssembling<Body>
:end-at: static_assert(solve::LoadScalable<Body>);
```

## Unknowns

The vectors of a problem are `petsc::Unknowns`, one entry per unknown, and it creates them
itself, so their layout and their communicator are its own. The matrix of the example takes its
pattern from the zones of integration.

```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
:start-at: "[[nodiscard]] petsc::OwnedUnknowns make_vector() const"
:end-before: // Evaluations.
:dedent: 4
```

## Residual and tangent

`assemble_residual(u, r)` writes r(u) = f_int(u) − λ f_ref at the trial load factor λ, and
`assemble_K_T(u, K_T)` its derivative. Each one clears its result and leaves it assembled. An
evaluation makes u the trial state and accepts nothing: a solver evaluates many states that it
then rejects.

```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
:start-at: /// r(u) = f_int(u) - lambda f, at the trial load factor.
:end-before: /// The stiffness K of the virgin material.
:dedent: 4
```

Throw a `fall_n::DomainError` when a state has no response, for example because a law has no
solution there. The nonlinear and the dynamic analyses take it as an attempt that failed, go
back to the accepted state and try a smaller step.

## State

A problem keeps its unknowns, its load factor and its history in two slots. `commit(u)` accepts u
whatever state was evaluated last, `revert()` discards the trial slot, and `restore(kept)` goes
back across any number of commits.

```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
:start-at: "void set_trial(petsc::Unknowns u)"
:end-before: // Load.
:dedent: 4
```

## Material points

A `Material` gives its points to any host. `material.points(n)` makes n of them, and
`material.points(n, host)` also hands the host to the source of the material, which reads it with
`at.host<HostType>()` and `at.index()` while the points are built ({doc}`add-material`). The
block that it returns has the verbs `respond`, `linearize`, `commit` and `revert`, and copying it
copies the history. So the whole material module, laws, fiber sections and failure criteria,
serves a problem that has no elements.

## Optional members

An analysis calls `setup()` before its first use of the problem when the member exists, and lends
the result of `dm()` to its PETSc solver when that exists. `make_vector()` and `make_matrix()`
suffice otherwise.

## A problem whose type is not known at compile time

`solve::Problem` holds a reference to any problem and models every concept, with one virtual call
per operation. An analysis of `solve::Problem` asks the handle in its setup which capabilities
the problem behind it offers, and throws a usage error that names the missing one.

```cpp
solve::Problem problem{body};
NonlinearAnalysis analysis{problem};
```

## Tests

- A patch test: a state that the discretization contains is reproduced to round-off.
- A refinement study against a closed form, with the observed order.
- The tangent against a finite difference of the residual.
- A step that fails leaves the accepted state as it was, and a run from a checkpoint repeats the
  run that followed it. The test `solve.problem_handle` solves three springs, a problem small
  enough to check by hand, with each analysis and through a checkpoint.
