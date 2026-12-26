# ADR 0017 — Type erasure per set of points, and points typed by their law

**Status:** proposed; supersedes the material part of {doc}`0005-type-erasure-boundaries`

## Context

ADR 0005 put a type-erasure boundary at every material point: an element held one erased
`Material` per integration point. The boundary was crossed for each point and each verb, with
two allocations per point, and the element could not evaluate its points in line. A model whose
elements all use one law paid for a flexibility that it did not use.

## Decision

The boundary moves from the point to the set of points of a host. `mat::PointBlock<Law>` is the
set of points of one law with the type of the law visible, and `mat::Block<Space>` erases that
type for a whole set. An element takes the type of its points as a template parameter with the
erased block as its default, `elem::Continuum<Space, KinematicPolicy, PointsType>`. A model
built from a material, `Model{domain, material}`, has elements with erased points, which serve
meshes with several laws, frames and two-scale models. A model built from a law,
`Model{domain, law}`, deduces elements whose points are typed by the law, where the law is
evaluated in line with no virtual call.

An element shows its points as views that own nothing, `material_points(u)`, and gives the
whole set through `points()`. A fiber section follows the same rule: a `mat::SectionLayout`
groups its fibers by material and evaluates each group on one law.

## Consequences

- **Easier:** one allocation per element for the state of its points. A researcher injects a
  storage of their own as `PointsType` without editing the element.
- **Easier:** the typed and the erased route give the same bits, which the tests compare.
- **Harder:** the type of a model built from a law depends on the law.
- **Harder:** a reader of points receives views and has to give the displacement at which it
  reads them.

## Alternatives considered

- **Always erased.** Rejected: simplest, with no static route and no place to inject a storage.
- **Always typed by the law.** Rejected: frames, two-scale models and exporters would become
  templates of the law or need an erasing law as a special case.
