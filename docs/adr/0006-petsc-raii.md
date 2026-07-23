# ADR 0006 — A single RAII wrapper for PETSc object ownership

**Status:** accepted

## Context

The solver layer is built on PETSc, whose objects (`Vec`, `Mat`, `KSP`, `SNES`,
`TS`, `PetscSection`, …) are C handles freed by matching `XxxDestroy` calls.
Managing those by hand across constructors, move operations, early returns and
exceptions is a reliable source of leaks and double-frees.

## Decision

Own every PETSc handle through **one move-only RAII template**,
`petsc::OwnedHandle<T, Destroy>`, which expresses the ownership contract once:
construct, `get()`, `ptr()`, `release()`, `reset()`, implicit conversion to the
handle, `operator bool`, and destruction via the supplied `Destroy`. The
per-type wrappers are thin aliases:

```cpp
using OwnedVec = OwnedHandle<Vec, VecDestroy>;
using OwnedMat = OwnedHandle<Mat, MatDestroy>;
// … KSP, SNES, TS, Section
```

## Consequences

- **Easier:** ownership is uniform and leak-safe by construction; the six
  wrappers stopped being six near-identical hand-written classes; call sites and
  includes are unchanged because the aliases keep the old names.
- **Harder:** the implicit conversion to the raw handle is convenient but must
  not be used to smuggle ownership out; correct move semantics of *aggregates*
  that own several handles (e.g. the FE² evolver) still have to be written by
  hand, and a hand-written move that forgets a handle is a latent bug.

## Alternatives considered

- **`std::unique_ptr` with a custom deleter per type.** Rejected: PETSc handles
  are already pointers, so this nests a pointer in a pointer and reads awkwardly
  at call sites; the bespoke wrapper matches PETSc's value-handle idiom.
- **Six independent wrapper classes.** Rejected as duplication — this ADR
  records their consolidation into `OwnedHandle`.
