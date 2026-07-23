# Adding an element (and its geometry and quadrature)

The element stack has three independent extension points, layered from geometry
to assembly. You can extend any one without touching the others.

```{mermaid}
graph TD
    quad["QuadratureStrategy<br/>(a rule)"] --> geo
    cell["cell value type<br/>(LagrangeElement, …)"] --> geo
    geo["ElementGeometry&lt;dim&gt;<br/>(type-erased geometry + rule)"] --> elem
    elem["element formulation<br/>(ContinuumElement, BeamElement, …)<br/>models FiniteElement"] --> serased["StructuralElement<br/>(type-erased for the mesh)"]
```

- A **quadrature** provides sample points and weights on the reference cell.
- A **cell geometry** provides the reference↔physical map and shape functions.
- `ElementGeometry<dim>` type-erases a `(cell, quadrature)` pair
  (→ {doc}`external-polymorphism`).
- An **element formulation** turns geometry + material into a residual and a
  tangent; it models the `FiniteElement` concept.

## Extension point 1 — a new quadrature rule

A quadrature models `QuadratureStrategy` (`numerics/numerical_integration/`):

```cpp
template <typename Q>
concept QuadratureStrategy = requires(std::size_t i) {
    { Q::num_integration_points } -> std::convertible_to<std::size_t>;
    { Q::reference_integration_point(i) } -> std::convertible_to<std::span<const double>>;
    { Q::weight(i) } -> std::convertible_to<double>;
};
```

The one invariant to honor (→ {doc}`../adr/0008-reference-cell-quadrature`): the
rule integrates over the **reference** cell as $\sum_i w_i\,f(\boldsymbol\xi_i)$
and does **not** multiply by the Jacobian — the element applies its own measure.
Your weights must sum to the reference-cell measure (2 per axis on $[-1,1]$;
$1/D!$ for the $D$-simplex). A new rule is a small value type with a static
`num_integration_points`, a `reference_integration_point(i)` returning the
$\boldsymbol\xi_i$ as a `span`, and a `weight(i)`. The Gauss–Legendre, Lobatto
and Radau families already exist; test a new rule by monomial exactness.

## Extension point 2 — a new cell geometry

A cell geometry is a **plain value type** — it inherits nothing
(→ {doc}`external-polymorphism`). It plugs into `ElementGeometry<dim>` because
`impl::OwningModel_ElementGeometry` forwards to the members it exposes. You must
provide:

- static: `dim`, `num_nodes`, and (optionally) `topological_dim`;
- node access: `id()`, `node(i)`, `point_p(i)`, `node_p(i)`, `bind_point`,
  `bind_node`;
- the map: `map_local_point(natural)` → physical coordinates;
- the Jacobian: `evaluate_jacobian(natural)`;
- shape functions: `H(i, natural)` and `dH_dx(i, j, natural)`;
- optionally a `ReferenceCell` type for face/subentity topology.

`LagrangeElement`, `SerendipityElement` and `SimplexElement` are the existing
cells. Once written, a cell is used by erasing it with a quadrature:

```cpp
ElementGeometry<3> geo{
    LagrangeElement<3,2,2,2>{tag, node_ids},   // your cell type here
    GaussLegendreCellIntegrator<2,2,2>{} };     // any QuadratureStrategy
```

`ElementGeometry` then gives you `differential_measure`, `integrate(f)`, face
extraction (`make_face_geometry`) and the reference↔physical map, uniformly and
with value semantics, so geometries live in a `std::vector`.

## Extension point 3 — a new element formulation

An element *formulation* consumes geometry + material and produces the quantities
the solver assembles. The solver only sees the `FiniteElement` concept
(`elements/FiniteElementConcept.hh`):

```cpp
template <typename E>
concept FiniteElement = requires(E e, E const ce, Mat K, Vec u, Vec f) {
    { ce.num_nodes()              } -> std::convertible_to<std::size_t>;
    { ce.num_integration_points() } -> std::convertible_to<std::size_t>;
    { ce.sieve_id()               } -> std::convertible_to<PetscInt>;
    e.set_num_dof_in_nodes();
    e.inject_K(K);                          // linear stiffness
    e.compute_internal_forces(u, f);        // residual  (SNES)
    e.inject_tangent_stiffness(u, K);       // tangent   (SNES)
    e.commit_material_state(u);             // state discipline
    e.revert_material_state();
};
```

Deliberately **excluded** from the concept (each formulation owns them): the
strain–displacement operator `B()`, the interpolation `H()`, and post-processing
accessors. That is by design — a `ContinuumElement` uses
$\mathbf{B} = \nabla^{\!s}$ (symmetric gradient, Voigt), a `BeamElement` uses
axial+bending+shear+twist kinematics, and the assembler does not need to know
which. Your formulation implements the inject/compute interface, builds its own
`B` from the `ElementGeometry`'s gradients, drives its `Material<Policy>` per
Gauss point, and honors `commit`/`revert_material_state`
(→ {doc}`../adr/0003-state-discipline`).

`ContinuumElement`, `BeamElement`, `TimoshenkoBeamN`, `MITCShellElement` and
`TrussElement` are the existing formulations; the two documented pitfalls
(`ContinuumElement` assumes `ndof == dim`; the MITC drilling penalty) are in
{doc}`../elements`.

## Heterogeneous meshes

A mesh holds elements of different formulations at once. `StructuralElement`
is the type-erased wrapper (same pattern again) that lets a container hold a
`BeamElement`, a `MITCShellElement` and a `TrussElement` side by side; a new
formulation joins a heterogeneous mesh by being dispatchable through it.
