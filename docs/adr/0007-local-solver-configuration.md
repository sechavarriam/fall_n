# ADR 0007 — Local, typed solver configuration instead of the global PETSc options database

**Status:** accepted

## Context

PETSc solvers are conventionally configured through a process-global options
database (`PetscOptionsSetValue`, `-snes_type …`). For a library that runs many
solvers in one process — a macro solver, one local solve per FE² coupling site,
diagnostic probes — global configuration is a hazard: one component's settings
leak into another's, and the behaviour depends on call order.

## Decision

Carry solver configuration in **typed value objects** and apply them to the
**local** solver instance. `NonlinearAnalysis` takes a list of
`NonlinearSolveProfile`s (SNES type, line search, tolerances, KSP/PC, factor
solver); each attempt configures its own `SNES`/`KSP`/`PC` from a profile, and
the driver tries the profiles in order until one is accepted. Library code does
not mutate the global options database on the hot path; where a local solver
needs specific settings, it sets them on its own objects after
`SNESSetFromOptions`.

## Consequences

- **Easier:** solver behaviour is reproducible and local; no cross-talk between
  the many solvers in a run; a multi-profile fallback strategy is expressible as
  data.
- **Harder:** the typed profile must cover the PETSc knobs the code needs (it
  is not a pass-through of every option string); a few opt-in utilities and
  prefixed sub-solver options still touch the global DB and are documented as
  such.

## Alternatives considered

- **Global options database throughout.** Rejected: order-dependent, leaks
  between solvers, and irreproducible across the FE² sites in one process.
- **A raw options-string map per solver.** Rejected: a typed profile catches
  mistakes at compile time and is self-documenting.
