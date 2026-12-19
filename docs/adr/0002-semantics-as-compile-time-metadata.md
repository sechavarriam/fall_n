# ADR 0002 — Encode physical/numerical semantics as compile-time metadata

**Status:** superseded by {doc}`0014-admissibility-as-interface-concepts`

## Context

Structural formulations carry semantics that are easy to get wrong silently: a
kinematic formulation has a specific work-conjugate strain/stress pair; a
formulation is only *available* for some element families; and even where a
formulation exists, its *solver route* may or may not be validated to
reference grade. Encoding these as prose comments or runtime flags lets the
code and the intended semantics drift apart — a model can be assembled from a
combination nobody validated, and nothing complains until the results are
wrong.

## Decision

Encode the semantics as **compile-time metadata**: `constexpr` catalogs and
concept-based traits, layered from the general to the specific:

1. what a formulation *means* (kinematic policy traits, conjugate pair) —
   `continuum/`;
2. whether it is *available* for an element family —
   `continuum/FormulationScopeAudit.hh`;
3. whether a *solver route* is validated for it —
   `analysis/AnalysisRouteAudit.hh`;
4. whether a concrete `Model + Solver` *slice* is instantiated and audited —
   `analysis/ComputationalModelSliceAudit.hh` and companions.

Element templates reject unsupported `family × formulation` combinations at
compile time, and the catalogs are exposed as structured `constexpr` data so
tests, the thesis and the docs can all cite one normative table.

## Consequences

- **Easier:** an unsupported combination fails to compile instead of producing
  wrong numbers; the catalogs are a single source of truth for "what does the
  library actually claim?" — used verbatim by regression tests and the
  manuscript.
- **Harder:** the metadata is real code that must be maintained alongside the
  formulations; the layering has a learning curve; over-conservatism is
  possible (a real capability kept `unsupported` until solver-level evidence
  catches up — which is the intended, honest default).

## Alternatives considered

- **Runtime registries / string tags.** Rejected: they push the check to run
  time and permit invalid slices to be built at all.
- **Comments only.** Rejected: comments cannot fail a build and drift
  immediately.
