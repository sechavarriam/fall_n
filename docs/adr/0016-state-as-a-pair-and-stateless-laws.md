# ADR 0016 — The state of a point is a pair, and a law keeps none of it

**Status:** accepted; refines {doc}`0003-state-discipline` and supersedes the material part of
{doc}`0005-type-erasure-boundaries`

## Context

In 0.1 a law carried two things. It was the response function, and it also stored the
internal variables α of one material point, with `stress(k)` and `commit(k)` on that stored α
and a second set of members, `stress(k, α)` and `commit(α, k)`, for an α kept outside. The
type-erased `Material` held one such law per integration point together with a stress update,
so every point owned a copy of the parameters of its law, an evaluation went through two
virtual calls, and the commit of an accepted step solved the local problem again. A fiber
section of 92 fibers held 92 laws. The thesis defines a material as the response functional
and assigns the state to the material point, and the code did not say the same.

## Decision

The state of a material point is the pair s = (K, α) of its strain and its internal
variables. A law is the functional (K, αₙ) ↦ (T, αₙ₊₁, D) and keeps no state. It has one
form, `respond(in, out)` on a const object, which reads the strain and the committed
variables and writes the stress, the variables after the increment and, when asked, the
tangent. `linearize` is an optional refinement that gives the tangent of a trial that
`respond` already solved.

`fall_n::Material<Space>` is the law behind a virtual interface. It is immutable and has no
state, and a copy of it is the same material. The points keep the state. A host, an element
or a section, asks its material for all its points at once and keeps them in one block, which
stores the committed α of each point and one trial. The commit of a point promotes the trial
that its host evaluated at the converged strain, and evaluates there only when the last trial
was elsewhere. The points of a host do not store their strain, which is the kinematics of the
displacement that the host already has.

The form of 0.1 is retired whole, with no compatibility layer: the members with an explicit
α, the α stored in a law, `mat::Instance`, the stress updates, the strain storages and the
law tiers.

## Consequences

- **Easier:** one law object serves every point of its material and every thread. A point is
  its α and one trial, with no copy of the parameters. The residual, the tangent and the
  commit of a step share one local solve. The code and the thesis name the same things.
- **Easier:** a criterion that accumulates, such as fatigue, keeps its variables next to α in
  the points, so they advance at the commit and come back with a checkpoint.
- **Harder:** a law written for 0.1 has to be rewritten as `respond`. A program that drove a
  `Material` as one point asks the material for the point.
- **Harder:** a law object cannot be evaluated on its own as a point. The tests of a law go
  through a point of its material.

## Alternatives considered

- **Keep both forms.** Rejected: two cores to maintain, test and document, and a notion in the
  code that the theory does not have.
- **Keep the form of 0.1 behind an adapter for one version.** Rejected: 0.1 has no users
  outside the campaigns of its author, which stay tied to its tag.
- **Store the internal variables of the whole model in one buffer with a commit index.**
  Rejected: it breaks value semantics, the commit of one element and the restoration of a
  copy.
