# ADR 0014 — Admissibility as interface concepts

**Status:** accepted; supersedes {doc}`0002-semantics-as-compile-time-metadata`

## Context

ADR 0002 encoded which formulation an element family supports, and how far each
analysis route was supported, as `constexpr` tables of support levels and
evidence. The element templates required a table row with a hand-set flag. The
flags could drift from the code: a formulation could be marked available for a
family whose element could not call it, and no numerical path read the support
levels or the route records, only tests did.

## Decision

Each element family accepts a formulation through a concept that checks the
members the element calls: `kin::Formulation` for the continuum element,
`kin::beam::Formulation` for the beam and `kin::shell::Formulation` for the
shell. `xfem::Continuum` refines `kin::Formulation` to the formulations whose
enriched kinematics it implements. A formulation that has the interface but is
outside the verified surface is handled by one explicit, documented check: a
`static_assert` with the reason (the corotational shell, known limitation T2) or
a compile-time and a run-time warning (the corotational continuum, known
limitation T3). The support tables, the route records and the descriptors of
the local models leave the library. The meaning of a formulation (its measure pair,
configurations and virtual-work statement) stays in
`kin::KinematicFormulationTraits`.

## Consequences

- **Easier:** the constraint and the code cannot drift, because the concept
  names what the element calls; a new formulation needs no table row.
- **Harder:** what the library has verified is stated in the known limitations
  and in the tests, not in a queryable table.

## Alternatives considered

- **Keep the tables as documentation.** Rejected: data that no numerical path
  reads is narrative, and it drifted from the code.
