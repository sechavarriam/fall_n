# Write an analysis

An analysis proposes states to a problem and decides which ones it accepts. It owns its solver and
its work vectors, and it names no element, node or load. This guide writes a static analysis that
keeps the initial stiffness in every iteration, for a problem whose tangent is not available or
costs too much to factorize. The code is that of `tests/api/own_analysis.cpp`.

{doc}`../explanation/solvers` describes the analyses of the library, and {doc}`add-problem` the
other side of the contract.

## Ask for what it uses

Each operation of a problem is a concept of `<fall_n/solve/capabilities.hh>`. An analysis constrains
its problem with the ones that it calls and with no other. This one needs the residual, the
stiffness, the two slots of the state and the load factor.

```{literalinclude} ../../tests/api/own_analysis.cpp
:language: cpp
:start-at: template <typename P>
:end-before: /// Static analysis with the initial stiffness
```

A `Model` offers them all. So does a problem that a program wrote, and a type that lacks one does
not compile, with a message that names the concept.

## Take its vectors and matrices from the problem

`make_vector()` and `make_matrix()` give objects with the layout and the communicator of the
problem, so the analysis works on one rank and on several. A matrix comes with the pattern that the
elements and the terms need.

```{literalinclude} ../../tests/api/own_analysis.cpp
:language: cpp
:start-at: explicit InitialStiffness(Problem& problem)
:end-before: /// Goes from the accepted state
:dedent: 4
```

The owners of `<fall_n/petsc/OwnedHandle.hh>` destroy the PETSc objects, and `FALL_N_PETSC_CHECK`
turns an error code into an exception.

## Accept or discard

```{literalinclude} ../../tests/api/own_analysis.cpp
:language: cpp
:start-at: "[[nodiscard]] bool step(double lambda)"
:end-before: "void set_max_iter(int n)"
:dedent: 4
```

- `unknowns(u)` gives the accepted state, from which the step starts.
- `assemble_residual(u, r)` evaluates a trial state, as many times as the method needs.
- `commit(u)` accepts u with the history and the load factor.
- `revert()` discards the trial, and the problem is as it was before the step.

An evaluation can throw `fall_n::DomainError` when u is outside the domain of a material. An
analysis that cuts its step treats it as an attempt that failed, as those of the library do.

## Without knowing the type of the problem

`solve::Problem` erases the type of a problem, and an analysis over it is compiled once. The handle
has every operation, and one that its problem does not offer throws. Ask before, in the setup:

```cpp
if (!problem.offers(solve::Capability::stiffness)) { /* say what is missing */ }
```

## The protocol of the library

The observers, the directors and `solve::adapt_steps` drive an analysis that models
`solve::Steppable`: `step()`, `step_until(target)`, `step_n(n)`, `time()` and `num_steps()`.
`solve::Checkpointable` adds `checkpoint()` and `restore(kept)`, which a problem with
`solve::StateCheckpointing` makes short. An analysis for one use does not need them.

## Tests

- `static_assert` that the analysis takes a problem and rejects a type that is not one.
- Solve a path with a closed form, with load and release.
- Make a step fail, and check that the problem is at its accepted state.
- Run it on the handle too.
