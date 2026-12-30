# ADR 0021 — The failure criteria of fibers belong to their materials

**Status:** accepted

## Context

Version 0.1 measured the demand of a frame element with two criteria of `solve`,
`MaxStrain` and `FirstNonlinearity`. Each read the strains of the fibers of the element at the
current displacement and told the materials apart by the role of the fiber: steel, confined
concrete or unconfined concrete. Neither had memory. The largest demand over a run was kept by
the observer `io::DamageTracker`, outside the model, so a restored checkpoint did not bring it
back, and it was sampled only at the steps that the observer saw.

Since 0.2 a failure criterion can live in the points of a material, `mat::PointCriterion`, put
with `material.with(criterion)`. It advances once per accepted increment, and its variables are
part of the points, so a checkpoint keeps them. The library gave no criterion of that kind, and
nothing carried the demand of the points to the analyses.

## Decision

The criteria of the fibers belong to their materials, and there is one route.

- `mat::StrainLimit` measures the strain of a uniaxial point against a limit in tension and
  another in compression. Each material carries its own, so the role of a fiber no longer
  selects a limit.
- `mat::Envelope` follows any criterion and keeps the largest demand that it gave at an accepted
  increment. The envelope is state of the point.
- A criterion may declare a name. The points give it with their demand, and it becomes the
  trigger label of the element.
- `solve::PointDemand` gathers the demand of the fibers of an element through
  `solve::FailureCriterion`, which stays as the interface per element together with
  `solve::CustomCriterion`, for a measure that is not of a point, such as a drift.
- An element without fiber sections gives the demand of its material points
  (`elem::DemandReporting`), and `solve::PointDemand` gathers it by the type of the element,
  without an interface. `solve::pause_on_damage` and `io::DamageTracker` take any criterion
  of the element type of their model (`solve::ElementCriterion`), so the one route serves a
  model of continuum elements, of bars or of shells. The `evaluate` of a criterion takes the
  element type itself: a criterion of the handle `fall_n::Element<3>` is not a criterion of a
  continuum element, which would otherwise be copied into one at every call.
- `solve::MaxStrain`, `solve::FirstNonlinearity` and `solve::OnsetStrains` are removed, and
  `io::DamageTracker` keeps no envelope of its own. `rc::make_section` takes `rc::OnsetStrains`
  to put the envelope of a strain limit on the cover, the core and the bars of a section.

## Consequences

- **Easier:** the envelope follows the checkpoints of the model and sees every accepted step.
- **Easier:** a criterion of the user, written against one point, serves every host of that
  point: a fiber, a bar or a continuum point.
- **Easier:** two materials with the same role can carry different limits.
- **Harder:** a program that passed `FirstNonlinearity` to `pause_on_damage` now builds its
  sections with their limits, `rc::make_section(spec, onset)`, and passes `PointDemand`.
- **Harder:** the label of the governing limit names the criterion and no longer the sign of the
  strain. The sign is read from the fiber.
- **Harder:** a fiber with a criterion keeps its variables and the stress of its last trial, and
  its evaluation goes through one more layer.

## Alternatives considered

- **Give `solve::FailureCriterion` a type-erased view of any element.** Rejected: every
  criterion written for the handle of the frame elements would change its parameter, and the
  demand of a continuum element would cost a virtual call and a new erased type. Since
  {doc}`0027-one-handle-for-any-element` the interface reads `fall_n::Element<3>`, which holds
  any element, and a model of one element type still pays no virtual call.
- **Add the envelope and the bridge and keep the criteria that read fibers.** Rejected: two
  routes to the same number, one with memory and one without.
- **Give the element criteria a memory of their own.** Rejected: that state would live outside
  the points and outside their checkpoints, which is what this decision removes.
