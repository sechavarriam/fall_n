# ADR 0001 — Concepts over inheritance for polymorphism

**Status:** accepted; amended by {doc}`0015-conventions-of-v0-1-0`, which allows CRTP for
static mixins that inject operations into strong types

## Context

A finite-element library is polymorphic in several dimensions at once: element
families, constitutive laws, kinematic formulations, quadrature rules, solver
policies. The classical C++ answer is runtime inheritance (abstract base
classes with virtual methods). But the inner loop of an FE code runs
per-element × per-Gauss-point × per-Newton-iteration; a virtual call and a
lost inlining opportunity there are paid millions of times per analysis. The
combinations are also mostly known at compile time — the element type, its
material and its formulation are fixed when a `Model<...>` is instantiated.

## Decision

Express contracts as **C++20/23 concepts** and resolve polymorphism at compile
time. An element models `FiniteElement`, a law models `ConstitutiveRelation`, a
rule models `QuadratureStrategy`, and so on (see {doc}`../reference/api/index`). Templates are
constrained by these concepts, so a mismatch is a readable compile error at the
point of use, not a link error or a runtime abort.

Inheritance is used only for plain data/interface reuse where no dispatch is
needed. The tree contains **no CRTP**. The Voigt tensor carriers `Strain<N>`
and `Stress<N>` derive their storage and operations from `VoigtVector<N>`, a
base parameterized by the component count and not by the derived type, and
every `template <typename Derived>` in `src/` is an `Eigen::MatrixBase<Derived>`
argument (verified by grep on 2026-09-29).

## Consequences

- **Easier:** the compiler inlines the hot path; contract violations surface as
  concept-check errors; the "what implements what" relationship is explicit and
  greppable.
- **Harder:** compile times grow with template instantiation; error messages,
  while better than SFINAE, are still verbose; documentation tooling (Doxygen/
  Breathe/Sphinx) strains on heavily-templated declarations
  (→ {doc}`0013-curated-api-reference`).
- Genuinely heterogeneous containers still need a runtime boundary; that is
  confined and deliberate (→ {doc}`0005-type-erasure-boundaries`).

## Alternatives considered

- **Virtual inheritance throughout.** Rejected: virtual dispatch in the
  per-Gauss-point constitutive call is the wrong cost at the wrong cadence.
- **Unconstrained templates (duck typing).** Rejected: the failure mode is an
  unreadable deep-instantiation error far from the mistake. Concepts move the
  error to the boundary and name the missing requirement.
