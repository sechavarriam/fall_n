# ADR 0005 — Confine type-erasure to heterogeneous-container boundaries

**Status:** accepted; its material part is superseded by
{doc}`0016-state-as-a-pair-and-stateless-laws` and {doc}`0017-points-typed-by-their-law`

## Context

{doc}`0001-concepts-over-inheritance` resolves polymorphism at compile time.
But some containers genuinely must hold heterogeneous objects at run time: a
mesh holds elements of different formulations; a model holds materials of
different constitutive laws; the FE² coordinator drives local models of
different kinds. Compile-time polymorphism cannot store those in one vector.

## Decision

Use **type-erasure only at those boundaries**, and make each boundary explicit:

- `Material<Policy>` is the type-erased material; `MaterialConstRef` /
  `MaterialRef` are its non-owning erased views for the assembly hot path
  (`materials/Material.hh`).
- `fall_n::Element<dim>` is the type-erased element (`<fall_n/Element.hh>`). It was two
  handles until {doc}`0027-one-handle-for-any-element`.
- The FE² subscale-model boundary is the `LocalModelAdapter` concept
  (`reconstruction/LocalModelAdapter.hh`).

Everything *behind* such a boundary stays statically typed; the erasure is a
thin, named seam, not a pervasive style.

## Consequences

- **Easier:** heterogeneous storage where it is genuinely needed, without
  paying virtual dispatch on the statically-known hot path; the erased seams are
  few and documented.
- **Harder:** each seam is hand-written boilerplate that can drift (the erased
  wrappers and their views must stay in sync with the underlying interface);
  the borrowed views require care about lifetimes.

## Alternatives considered

- **`std::variant` of every concrete type.** Rejected: it leaks the closed set
  of types into every consumer and defeats open extension.
- **Type-erase everything uniformly.** Rejected: that reintroduces the runtime
  dispatch cost {doc}`0001-concepts-over-inheritance` set out to avoid, on paths
  where the type is statically known.
