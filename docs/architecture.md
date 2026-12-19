# Architecture

This page states the deliberate architectural decisions behind `fall_n` and
the reasoning for each. The intent is that a new contributor can understand not
only *what* the code does but *why it is shaped the way it is* — and can tell
which choices are load-bearing (do not casually undo them) from which are
incidental.

Each decision is recorded as an **Architecture Decision Record (ADR)** under
{doc}`adr/index`. This page is the narrative summary; the ADRs carry the full
context, consequences and the alternatives that were weighed.

## The five load-bearing decisions

1. **Concepts over inheritance.** Polymorphism is expressed with C++20/23
   concepts, resolved at compile time. Runtime type-erasure appears only at
   the few boundaries where a container must hold genuinely heterogeneous
   objects. The tree contains no CRTP: static reuse such as `Strain<N>` and
   `Stress<N>` deriving from `VoigtVector<N>` is plain inheritance from a
   base parameterized by the component count, not by the derived type.
   → {doc}`adr/0001-concepts-over-inheritance`,
   {doc}`adr/0005-type-erasure-boundaries`

2. **Semantics in the type system.** Kinematic formulation and the
   work-conjugate stress/strain pairing are encoded as compile-time metadata
   (`KinematicFormulationTraits`), not runtime flags. Each element family
   accepts a formulation through a concept that checks the members the element
   calls (`kin::Formulation`, `kin::beam::Formulation`,
   `kin::shell::Formulation`), so an element paired with a formulation of
   another family is a compile error. →
   {doc}`adr/0014-admissibility-as-interface-concepts`,
   {doc}`adr/0008-reference-cell-quadrature`

3. **Explicit state discipline.** Constitutive and model state advance through
   an explicit commit / rollback / checkpoint chain. Trial state is never
   written into committed history, so a diverged solve can bisect, switch
   solver, or run continuation without corrupting the next step. →
   {doc}`adr/0003-state-discipline`

4. **Header-first, self-contained.** The library is consumed by including
   headers; every header compiles on its own. This keeps the build model
   simple and makes the include graph honest. →
   {doc}`adr/0004-header-first-self-contained`

5. **Local configuration, not global mutation.** Solver configuration is
   carried by typed value objects (`NonlinearSolveProfile`) applied to the
   local SNES/KSP/PC, rather than by mutating PETSc's global options database
   from library code. → {doc}`adr/0007-local-solver-configuration`,
   {doc}`adr/0006-petsc-raii`

## Layering

```{mermaid}
graph TD
    subgraph core["Core library (public)"]
        geom[geometry / numerics]
        elem[elements]
        mat[materials]
        cont[continuum]
        an[analysis]
        recon[reconstruction]
        xf[xfem]
    end
    subgraph appendix["Campaign appendix (not public API)"]
        val[validation]
    end
    geom --> elem
    mat --> elem
    cont --> elem
    elem --> an
    an --> recon
    xf --> recon
    val -.uses.-> an
    val -.uses.-> recon
```

The `validation/` tree is a thesis-campaign appendix — benchmark baselines and
drivers — that *uses* the core but is not part of the public surface. The core
never depends on it. → {doc}`adr/0010-validation-is-appendix`,
{doc}`adr/0009-materials-factory-seam`

## Written records

The project keeps three deliberately-separate written records; conflating them
is a documented anti-pattern. → {doc}`adr/0011-three-written-records`

```{toctree}
:hidden:

adr/index
```
