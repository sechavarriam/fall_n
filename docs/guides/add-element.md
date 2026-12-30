# Add an element

An element in fall_n is a plain class that models the concept `fall_n::FiniteElement` of
`include/fall_n/FiniteElement.hh`. `fall_n::Model` stores elements by value, and the analyses
call the members of the concept. Optional members, such as mass or output records, are the
capability concepts of `include/fall_n/elem/capabilities.hh`. This guide covers the protocol,
how a model holds its elements, the cells and quadrature rules an element integrates on, the
kinematic formulations, the tests an element passes and the files a contribution touches.
{doc}`../explanation/elements` describes the elements of the library, and
{doc}`../reference/api/elem` and {doc}`../reference/api/kin` document their members.

## The element protocol

`fall_n::FiniteElement` requires these members, with `u` and `f` of type `petsc::DofField`, a
vector with one entry per degree of freedom of the DM of the model, and `K` a PETSc matrix
{cite:p}`PETScUsersManual2026`. A member that takes a raw `Vec` does not model the concept.

| Member | Caller | Effect |
|---|---|---|
| `num_nodes()`, `num_points()`, `plex_id()`, const | the handles, the exporters | number of nodes, number of integration points, DMPlex point of the cell |
| `declare_dofs(map)`, const | the constructors of `Model` | declares in the `fall_n::DofMap` of the model the fields that the element uses on its nodes |
| `index_dofs(map)` | `Model::setup()`, once the unknowns have a number | reads from the map the local indices of the unknowns of the element, which it keeps |
| `add_K(K)` | linear assembly | adds the element stiffness K_e |
| `add_internal_force(u, f)` | residual callback of the nonlinear solver | adds the internal force f_int at u |
| `add_K_T(u, K)` | Jacobian callback of the nonlinear solver | adds the tangent stiffness K_T at u |
| `commit(u)` | the analyses, after a converged step | commits the material state at u |
| `revert()` | the analyses, after a rejected step | returns to the last committed state |

The field `u` includes the prescribed values. The element adds its contribution with
`ADD_VALUES` and does not assemble `f` or `K`. The kinematic operators B and N, the material
points and the output stay out of the protocol, so each element type defines its own. The
smallest model of the concept is the mock of the test `api.element_concept`.

```{literalinclude} ../../tests/api/element_concept.cpp
:language: cpp
:start-at: struct MockContinuum {
:end-before: struct MockBeam {
```

```{literalinclude} ../../tests/api/element_concept.cpp
:language: cpp
:start-at: // 1. Mocks satisfy FiniteElement
:end-before: // 2. Element (type-erased wrapper) satisfies FiniteElement
```

Assert the concept in the header of the element, as `include/fall_n/elem/Truss.hh` does for its
instantiations, so that a missing member fails there.

Besides the concept, a model reads static members of the element type, because `Model<ElementType>`
has no other parameter. `space_type` names the constitutive space of its material. The spatial
dimension is the member `dim` of the element (concept `elem::Dimensional`) or, without it, that of
the space. `elem::Truss` declares `dim`, because its law works in `mat::Uniaxial`. An element that
gives neither does not compile in a model. The test `api.element_concept` checks what each element
of the library declares.

```{literalinclude} ../../tests/api/element_concept.cpp
:language: cpp
:start-at: // 4. Every element declares
:end-before: // 5. Model takes its dimension
```

## How a model holds its elements

`Model<E>` stores a `std::vector<E>` and keeps a pointer to its `fall_n::Domain`. Its
constructors take a built domain and fill the vector in one of three ways.

- `Model(domain, material)` makes one element per cell from a `mesh::Cell<dim>*` and a copy of
  the `fall_n::Material`. `Model(domain, law)` wraps the law in a material first, and
  `Model(domain, materials, default_material)` chooses the material by the physical group of each
  cell. These constructors exist when `E` is constructible from `(mesh::Cell<dim>*,
  Material<Space>)`.
- `Model(domain, elements)` takes elements built by the caller, for an element that needs more
  than a cell and a material (a truss with its area) or the elements that `elem::FrameBuilder`
  makes.
- Class template argument deduction gives `Model{domain, material}` the element type
  `elem::Continuum<S, kin::SmallStrain>` for a continuum space S, and `Model{domain, elements}`
  the type of the elements when it declares `space_type` and `ndof`. No guide takes a map of
  materials, so a model built with one names its type.

Each constructor then calls `declare_dofs(map)` on every element. `Model::setup()` numbers the
unknowns, once the constraints are known, and calls `index_dofs(map)`.

## The unknowns of an element

The unknowns of the nodes belong to the model and not to the domain, so several models can
stand on one domain. The model keeps them in a `fall_n::DofMap`, on a clone of the DMPlex of the
domain {cite:p}`KnepleyKarpeev2009_DMPlex`. A node carries fields. A field is a type with a
name and a number of components, a model of `mesh::Field`, and the library gives
`elem::Displacement<dim>`, `elem::Rotation<dim>` and `xfem::EnrichedDisplacement<dim>`. An element
that needs another unknown adds its type.

```cpp
struct Temperature {
    static constexpr std::string_view name = "temperature";
    static constexpr std::size_t num_components = 1;
};

void declare_dofs(fall_n::DofMap& map) const
{
    for (std::size_t a = 0; a < geometry_->num_nodes(); ++a) {
        map.declare<elem::Displacement<3>>(geometry_->node_id(a));
        map.declare<Temperature>(geometry_->node_id(a));
    }
}
```

A node carries the union of the fields that its elements declare, whatever the order of the
elements, so a bar with a displacement and a beam with a displacement and a rotation share a node.
An element asks the map for its own fields and never counts the unknowns of a node.
`map.dofs<elem::Rotation<3>>(node)` gives the local indices of the rotation. A field can repeat on a
node under an integer tag, the second argument of `declare` and `dofs`: the enriched vectors of
a crack plane carry the id of the plane. {doc}`../adr/0026-the-unknowns-belong-to-the-model`
gives the reasons.

A model that mixes element types stores a type-erased handle {cite:p}`Cleeland1997_ExternalPolymorphism`.
`fall_n::Element<dim>` accepts any `FiniteElement` of that dimension and forwards an optional
member when the held element models the capability that names it. Without the capability it
returns a default (an empty vector, zero density, consistent mass). `as<T>()` gives the held
element when it is a `T`, and a null pointer when it is not. The constructor is explicit, so a
program wraps an element where it says so.

```cpp
std::vector<fall_n::Element<3>> elements;
elements.emplace_back(wall_cell);     // an elem::Continuum<mat::Solid3D>
elements.emplace_back(coupling_beam); // an elem::Beam<mat::Timoshenko3D, 3>
fall_n::Model model{domain, std::move(elements)};
```

`fall_n::FrameModel<dim>` is the name of `Model<Element<dim>>` in a program of frames and shells.
{doc}`../adr/0005-type-erasure-boundaries` explains why the type erasure stops at these
containers, and {doc}`../adr/0027-one-handle-for-any-element` why there is one handle.

A program that knows its element types when it is compiled may list them instead. An
`elem::ElementBlocks` keeps each type in its own contiguous block, and the model calls the elements
without a virtual function.

```cpp
fall_n::elem::ElementBlocks<Wall, Beam> elements; // any number of distinct types
elements.push_back(wall_cell);
elements.push_back(coupling_beam);
fall_n::Model model{domain, std::move(elements)}; // Model<Wall, Beam>

for (auto&& element : model.elements()) {          // every element, in the order they came
    element.section_snapshots(model.displacement()); // empty for a wall
}
for (Beam& beam : model.elements().block<Beam>()) {  // the beams, by their own type
}
```

The loop variable is an `elem::ElementRef`, a value that refers to the element, so a loop that
changes the elements binds it with `auto&&`. The list also moves an error to the compiler: an
analysis that asks for the lumped mass of every element does not compile when one type of the list
has none.

Both models assemble in the order in which the elements came and give the same bits. A model that
lists its types can also assemble one type after the other. Its loops then run over elements of
one type, and the sums agree with those of the first order to rounding.

```cpp
model.set_assembly_order(fall_n::elem::AssemblyOrder::by_type); // arrival unless it is called
```

{doc}`../adr/0028-a-closed-list-of-element-types` gives the reasons.

An element must be copyable, and a copy must carry its material state. `Model::checkpoint` copies an
element that says nothing more, and the analyses restore that copy when a step fails. An element that
keeps its points in the set that its material makes, `material.points(n, host)`, gets this for free:
copying the set copies the internal variables of its points, and the copies share the law.

An element that lists its state is not copied. The list is a member `each_variable`, with the fields
that change along an analysis and that a failed step has to put back:

```cpp
template <class Visitor>
void each_variable(Visitor&& visit) { visit(points_); }
```

The checkpoint then keeps the history of the points alone, and the state of the element can go to a
restart file ({doc}`resume`). `elem::StateListing` says what a field may be. The trial state, the
cell, the indices of the unknowns and the data of the element stay out of the list. A term with
memory lists its own in the same way.

## Cells and quadrature

An element integrates on a `mesh::Cell<dim>`, a type-erased pair of a bound cell
(`mesh::Lagrange`, `mesh::Spectral`, `mesh::Serendipity` or `mesh::Simplex`) and a quadrature rule. The cell maps
its reference cell isoparametrically {cite:p}`Hughes2000_FEMlinearStaticDynamic`. Its members
use these names.

| Member | Value |
|---|---|
| `node_id(a)`, `node_point(a)` | id and position of local node a |
| `num_points()`, `xi(g)`, `weight(g)` | number of integration points, natural coordinates ξ_g and weight w_g of point g |
| `shape(i, ξ)`, `shape_derivative(i, j, ξ)` | N_i(ξ) and ∂N_i/∂ξ_j, a derivative with respect to the natural coordinate |
| `jacobian(ξ)`, `measure_density(ξ)` | J = ∂x/∂ξ (dim × tdim) and the density J_e with dV = J_e dV̂ |
| `tdim()`, `plex_id()`, `group()` | topological dimension, DMPlex point, physical group |

The measure density is |det J| for a cell of full dimension, ‖J₁‖ for a line, ‖J₁ × J₂‖ for a
surface in 3D and √det(JᵀJ) otherwise. The element forms ∂N/∂x from ∂N/∂ξ and J itself.

A rule models `gauss::Rule`, with a static `num_points`, `xi(i)` and `weight(i)`. Its weights
exclude the Jacobian of the element map and sum to the measure of the reference cell, 2^d on
[−1, 1]^d and 1/D! on the unit D-simplex ({doc}`../adr/0008-reference-cell-quadrature`). The
families are `gauss::Legendre`, `gauss::Lobatto`, `gauss::Radau`, `gauss::SimplexRule` and
`gauss::ConicalProduct`. A cell receives its rule when the domain adds it, as in
`domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<2>{}, id, nodes)`.

A rule of your own is a type with those three members. This one has 14 points on the cube and is
exact to degree 5, where a product of Gauss rules needs 27 points:

```{literalinclude} ../../tests/api/own_rule.cpp
:language: cpp
:start-at: /// The 14-point rule
:end-before: using Hex20
```

A cell takes it like the rules of the library, `domain.add_cell<mesh::Serendipity<3, 3, 2>>(
FourteenPoints{}, id, nodes)`, and the elements work on that cell without a change.

### A family of cells of your own

The library reads a family of cells through its reference cell, a type that models
`geom::ReferenceCell`: the number of nodes and their natural coordinates, the shape functions with
their derivatives, and the rule of a cell. `mesh::BoundCell<Dim, Reference>` maps it through the
positions of the nodes, and the result goes to `Domain::add_cell` like any other cell. The elements
of the library then work on it without a change, and the natural derivatives at the points of the
rule are tabulated once for the family.

This triangle has a fourth node at its centroid, whose function is the cubic bubble. The members
about faces let `Domain::add_plane_faces` and `Domain::face_sides` find its sides, and a family
without them only lacks those two operations.

```{literalinclude} ../../tests/mesh/spectral.cpp
:language: cpp
:start-at: /// Triangle with a node at its centroid
:end-before: static_assert(geom::ReferenceCell<BubbleTriangle>);
```

```cpp
using Cell = fall_n::mesh::BoundCell<2, BubbleTriangle>;
domain.add_cell<Cell>(Cell::rule_type{}, tag, nodes);
```

`mesh::Spectral`, the family with its nodes at the Gauss–Lobatto points, is written in this way
over `geom::SpectralCell`. A reference cell whose nodes form a lattice and that gives its `extents`
also serves `mesh::make_box`, and the mesh file for ParaView draws it as linear cells between its
nodes.

### Evaluation at a point

The truss element shows a point evaluation on a line cell. It reads ξ_g, w_g and J_e, takes the
unit tangent from J and builds the row of B from ∂N/∂ξ. Its kinematic formulation is a template
parameter: the branch of the linear one uses the reference tangent, and the other asks the
formulation for the strain of the current stretch.

```{literalinclude} ../../include/fall_n/elem/Truss.hh
:language: cpp
:start-at: /// Kinematic state of integration point gp for the element displacements u_e
:end-before: /// Commits every point at the axial strain of u_e.
:dedent: 4
```

The members of the protocol then sum over the points. `petsc::add_matrix` adds K_e in row order
through `MatSetValuesLocal`, whatever the storage order of the Eigen matrix.

```{literalinclude} ../../include/fall_n/elem/Truss.hh
:language: cpp
:start-at: /// Declares the fields of the element on every node of the cell, before the model numbers
:end-before: /// Internal force f = Σ_g A σ_g dV_g Bᵀ for the element displacements u_e_dyn [F].
:dedent: 4
```

```{literalinclude} ../../include/fall_n/elem/Truss.hh
:language: cpp
:start-at: /// Adds the tangent K_T = Σ_g A E_t,g dV_g BᵀB of the displacements in u_local into
:end-before: /// Tangent K_T = Σ_g A E_t,g dV_g BᵀB for the element displacements u_e_dyn.
:dedent: 4
```

The commit takes the converged displacement. When it is the displacement of the last
evaluation of every point, the set accepts the trials of its points and no law is evaluated.
Otherwise the element computes the strain of each point and commits the point there. The points
store no strain. `revert()` discards the trials of the set.

```{literalinclude} ../../include/fall_n/elem/Truss.hh
:language: cpp
:start-at: /// Commits every point at the axial strain of u_e.
:end-before: /// One PointRecord per integration point for u_e
:dedent: 4
```

The stress comes from `respond(gp, strain, stress)` of the set, which evaluates the law of the
point from its committed internal variables and keeps the result as the trial of the point.
The tangent comes from `linearize(gp, strain, tangent)`, which reuses that trial when the law
can. `add_K` uses the initial tangent of each point, the tangent of the virgin law.
{doc}`add-material` describes what a law offers.

## Kinematic formulations

An element that supports several kinematic formulations takes the formulation as a template
parameter and constrains it with a concept that lists the members the element calls. A
formulation that lacks one, or belongs to another element family, fails to compile.

| Element | Concept of its formulation | Formulations |
|---|---|---|
| `elem::Continuum<Space, KinematicPolicy>` | `kin::Formulation<P, dim>`: `is_spatial`, `has_geometric_stiffness`, `b_matrix`, `evaluate` returning a `kin::Evaluation`, `geometric_stiffness` when K_σ is added, on the gradients ∂N/∂X of a point or on its cell, and a `kin::FormulationTraits<P>` specialization | `kin::SmallStrain`, `kin::TotalLagrangian`, `kin::UpdatedLagrangian`, `kin::Corotational` |
| `elem::Beam<Space, Dim, KinematicPolicy>` | `kin::beam::Formulation<P, Dim>`: `is_linear`, `State`, `Kinematics`, `make_axes`, `evaluate`, `global_force`, `global_tangent`, `commit` | `kin::beam::SmallRotation`, `kin::beam::Corotational` |
| `elem::Shell<NNodes, ...>` | `kin::shell::Formulation<P, 6 NNodes>`: `is_linear`, `make_axes`, `extract_local_dofs`, and for a nonlinear formulation `update_frame` and `tension_stiffness` | `kin::shell::SmallRotation` |

The compile checks under `tests/kin/rejects/` give each family a formulation of another family
or a type that is no formulation (`fall_n_compile_fail`), and the accepted formulations as a
positive control (`fall_n_compile_pass`). A shell
element that names `kin::shell::Corotational` and the experimental `kin::Corotational`
continuum are known limitations listed in `CHANGELOG.md`. A continuum element with
`kin::Corotational` models `elem::Experimental`, and `Model::setup` logs a warning for a model
that holds one.

## Optional capabilities

An element adds a member of `include/fall_n/elem/capabilities.hh` when a caller needs it. The
callers test the concept, so an element without the member compiles and the caller skips it or
uses a default.

| Concept | Member | Caller |
|---|---|---|
| `elem::KernelEvaluating` | `gather(u_local)`, `internal_force(u_e)`, `K_T(u_e)`, `dofs()` | `Model` evaluates such elements in parallel and adds their contributions afterward, for every analysis; behind a handle, an element without the kernel is added through `add_internal_force` and `add_K_T` |
| `elem::DofIndexed` | `dofs()`, const | `Model::make_matrix`, which takes the nonzero pattern from the lists of the elements; without them it takes the one of the cells of the mesh |
| `elem::Inertial`, `elem::DensitySettable` | `density()`, `set_density(ρ)` | `Model::set_density`, the handles |
| `elem::MassAssembling` | `add_mass(M)` | `Model::assemble_M` |
| `elem::LumpingSettable`, `elem::LumpingReadable` | `set_lumping(policy)`, `lumping()` | `Model::set_lumping`, the handles; without them the element keeps its mass and the model logs a warning |
| `elem::MassLumping` | `add_lumped_mass(m)`, one positive entry per degree of freedom | `Model::lumped_mass`, for `ExplicitAnalysis` |
| `elem::InertiaSettable` | `set_rotary_inertia(policy)`, for an element with rotations | `Model::set_rotary_inertia`, the handles |
| `elem::FieldReporting` | `fields(u_local)`, one record per integration point | `fall_n::Element`, the VTK model exporter |
| `elem::MaterialPointed` | `points()` and `material_points(u_local)`, views of the points at a displacement; or `material_points()` for points that keep their strain | `Model::snapshot`, `fall_n::Element`, the VTK model exporter |
| `elem::CellBound` | `cell()` | `fall_n::Element`, the VTK model exporter |
| `elem::StressReporting` | `reported_stress(gp, u_e)` | `Model`, `fall_n::Element`, the VTK model exporter |
| `elem::Sectioned`, `elem::SectionReporting` | `sections()`, `section_snapshots()` | `fall_n::Element`, the damage triggers of `solve` |
| `elem::DemandReporting` | `num_points()` and `points()`, a set that gives `demand(i)` and `demand_name(i)` | `solve::PointDemand`, and with it `pause_on_damage` and `io::DamageTracker` |
| `elem::DisplacementSource` | `global_displacement(ξ, u_local)` | the VTK frame exporter |
| `elem::Grouped` | `group()` | `Model::set_density`, which refuses a density map for an element without it |

## The patch test

An element that is consistent reproduces a field that lies in its discrete space exactly. The test
`elem.patch` (`tests/elem/patch.cpp`) builds small meshes with distorted interior nodes,
prescribes a linear displacement field on the boundary nodes and solves the linear elastic
problem with `NonlinearAnalysis`. The interior nodal values must match the field to 1e-10 of
its scale, and every integration point must carry the constant strain and stress of the field to
1e-9 of their scale. The case of the truss shows the whole pattern.

```{literalinclude} ../../tests/elem/patch.cpp
:language: cpp
:start-at: // Straight chain of NN-node bars along the axis
:end-before: // Small-rotation beam field along the axis t
```

```{literalinclude} ../../tests/elem/patch.cpp
:language: cpp
:start-at: TEST_CASE("two-node trusses reproduce a linear field along an oblique chain")
:end-before: //  Timoshenko beams
```

An element that you add gets a case in this file. Other tests of the library show further checks
worth repeating. `tests/elem/state_revert.cpp` runs commit and revert through the handles and a
solve, and `tests/elem/beam.cpp` compares the tangent of the corotational beam with a central
difference of its internal force. {doc}`../explanation/verification` lists what each test
establishes.

## Steps

1. **Header.** Write `include/fall_n/elem/<Name>.hh`, named after its main type. It starts with
   the two SPDX lines, `#pragma once` and a `/// \file` paragraph of at most six lines that
   names the types and the bibliography keys it implements. The element lives in `fall_n::elem`,
   declares `space_type` and `ndof`, documents every public member and asserts
   `FiniteElement` for its instantiations. Doxygen fails the documentation job on an
   undocumented public entity.
2. **Umbrella.** `tools/umbrellas.py --write` adds the header to `include/fall_n/elem.hh`, and the
   CI runs `tools/umbrellas.py --check`.
3. **Tests.** Add a case to `tests/elem/patch.cpp`. Tests of the element itself go in
   `tests/elem/<topic>.cpp`, registered in `tests/CMakeLists.txt` with
   `fall_n_test(elem <topic>)`, which gives the CTest name `elem.<topic>`, the label `unit` and
   the target `test_elem_<topic>`. Template arguments that the element rejects get a source under
   `tests/elem/rejects/` registered with `fall_n_compile_fail`, next to the positive control
   `elem.rejects_ok`. {doc}`../reference/tests` lists the suite.
4. **Names and comments.** Follow {doc}`../dev/style` and run its checkers, which the CI runs
   with `--strict`. The stiffness operators keep their symbols in member names (`add_K`,
   `add_K_T`).
5. **Changelog.** Add an entry under "Added" in `CHANGELOG.md`.

The commands below, run from the root of the repository, cover steps 2 to 4 with the `release`
preset of {doc}`install`.

```powershell
py -3.12 tools/umbrellas.py --write
py -3.12 tools/naming/check.py --paths include tests examples --strict
py -3.12 tools/lint/comments.py --paths include tests examples --strict
py -3.12 tools/naming/check_layers.py --strict
cmake --build build-release --target test_elem_patch test_api_element_concept
ctest --test-dir build-release -R '^(elem\.patch|api\.element_concept)$' --output-on-failure
```
