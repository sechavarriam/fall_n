# ADR 0008 — Quadrature rules integrate over the reference cell and exclude the Jacobian

**Status:** accepted

## Context

Numerical integration over an element can attach the element's differential
measure (the Jacobian determinant $|J|$) in one of two places: inside the
quadrature rule, or in the element that owns the geometry. If different rules
make different choices, the element assembly cannot treat them uniformly, and a
double- or missing-$|J|$ bug is easy and silent.

## Decision

A `QuadratureStrategy` integrates over the **reference** cell as
$\sum_i w_i\, f(\boldsymbol\xi_i)$ and **does not** multiply by $|J|$ — the
element applies its own differential measure. Consequently the weights sum to
the reference-cell measure (2 per axis on $[-1,1]$ for the Gauss families,
$1/D!$ for the $D$-simplex). This invariant is shared by every rule
(Gauss–Legendre/Lobatto/Radau line rules, the tensor-product cell integrators,
and the simplex integrator).

## Consequences

- **Easier:** the element assembly multiplies by $|J|$ in exactly one place,
  independent of the rule; rules are interchangeable and independently testable
  by monomial exactness.
- **Harder:** the contract must be honored by every new rule and known by every
  element author — hence it is stated on the concept and every integrator.

## Alternatives considered

- **Rules that fold in $|J|$.** Rejected: it couples the rule to the geometry,
  makes the "who applies the measure" question rule-dependent, and complicates
  reduced/selective integration where the measure and the sampling differ.
