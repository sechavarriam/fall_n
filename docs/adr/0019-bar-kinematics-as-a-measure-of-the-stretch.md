# ADR 0019 — A bar takes its kinematics as a measure of its stretch

**Status:** proposed

## Context

In 0.1 the bar element `elem::Truss` measured the small strain on its reference axis and had no
geometric stiffness. It served the bars embedded in a solid and small-displacement trusses, and
not a space truss that moves far, a cable or a snap-through. It also gave no view of its
material points, so the readers that list the points of a model did not see a truss. The beam
already took its kinematics as a template parameter, with a formulation that removes the rigid
rotation.

A bar is simpler than a beam or a solid. Its motion at a point is the current tangent of its
axis, a = t + g, whose length is the stretch λ. Every exact formulation of a bar uses that same
motion. The total Lagrangian, the updated Lagrangian and the corotational descriptions differ
only in the strain s(λ) that the law reads and in the stress that is conjugate to it.

## Decision

`elem::Truss<Dim, NNodes, KinematicPolicy, PointsType>` takes a `kin::truss::Formulation`. The
linear formulation, `kin::truss::SmallStrain`, is the default and keeps the expressions of 0.1.
It is the only linear one, so a formulation of a continuum or of a beam is not accepted by
mistake. Any other gives `measure(at)`, a `kin::truss::Measure` with the strain s, its derivatives s′ and
s″, and a factor c with its derivative that turns the stress of the law into the stress
conjugate to s per unit reference area. The element builds the row of the strain, the internal
force and the tangent with its geometric stiffness from those five numbers, with one code for
every formulation.

The library gives `Corotational` (λ − 1 with the nominal stress), `TotalLagrangian`
(Green–Lagrange with the second Piola–Kirchhoff stress), `Logarithmic` (ln λ with the Kirchhoff
stress) and `UpdatedLagrangian` (Almansi with the Cauchy stress on the current area). The last
one writes down the hypothesis that it needs, a constant volume, because a uniaxial law does not
give the contraction of the section.

The stretch reaches a formulation as a carrier, `kin::truss::Stretch`, with λ and with
q = ½(λ² − 1) = t · g + ½ g · g. The element forms q from the displacement gradient, and the
formulations of the library write their strain in it.

A bar gives views of its material points as every other element does, and
`Model{domain, material, area}` makes a model of bars.

## Consequences

- **Easier:** a space truss, a cable net or an arch that snaps through is a model of bars with
  another template argument, and any uniaxial law serves it.
- **Easier:** a strain measure of another library is a struct with two members, written without
  touching the element.
- **Easier:** the readers of material points see a truss.
- **Harder:** a law has to be calibrated in the measures of the formulation that uses it. The
  formulations agree at small strains and differ at large ones, and the element cannot check
  that a law and a formulation match.
- **Harder:** output that lists material points gains those of the bars, a change of results
  that the changelog declares.

## Alternatives considered

- **Reuse the continuum formulations of `kin`.** Rejected: they take a deformation gradient of
  the dimension of the space, and a bar has a tangent vector. An adapter would hide the fact
  that the formulations of a bar share one motion.
- **One fixed exact formulation, the corotational one.** Rejected: a law fitted to a true
  stress–true strain curve needs the logarithmic pair, and the choice costs one small struct
  per measure.
- **`measure(λ)`, with the stretch as one number.** Rejected: a strain formed from λ, such as
  λ − 1, loses the digits of a small strain to the difference of two numbers close to one,
  and leaves a strain of the order of 10⁻¹⁶ in a bar at rest that is not along an axis. The
  carrier costs one more number per point and keeps the signature open to what a later
  formulation may need.
- **An updated Lagrangian bar without a hypothesis on the area.** Not possible with a uniaxial
  law: the Cauchy stress acts on the current area, which only the lateral strain gives.
