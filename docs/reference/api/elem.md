# fall_n::elem

`fall_n::elem` holds the element kernels: the isoparametric continuum element, the bar, the
two-node and N-node Timoshenko beams and the flat MITC shell, the constitutive sites that bind
a material to an integration point, the type-erased handle of frame and shell elements, the
frame builder, the mass forms and the optional capabilities that an element may provide beyond
`fall_n::FiniteElement`. It is layer 11 of the layer table of {doc}`../../dev/style`, the layer
that also holds `fall_n::Element` and the concept `fall_n::FiniteElement` ({doc}`fall_n`). The
umbrella header is `<fall_n/elem.hh>`. The elements are explained in
{doc}`../../explanation/elements`, and {doc}`../../guides/add-element` shows how to write one.

## Continuum and bar elements

`Continuum<Space, KinematicPolicy>` is the isoparametric continuum element. It holds one
`MaterialPoint` per integration point and takes a kinematic policy of {doc}`kin` (small strain
by default, total or updated Lagrangian, corotational) that supplies the strain–displacement
matrix, the stress measure and the geometric stiffness
{cite:p}`bathe2014_FiniteElementProcedures,BonetWood2008`. It assembles consistent and row-sum
masses and exports a `PointRecord` per integration point. `Truss<Dim, NNodes>` is the 2- or
3-node bar with one uniaxial law per integration point and axial small strain.

```{doxygenclass} fall_n::elem::Continuum
:members:
```

```{doxygenclass} fall_n::elem::Truss
:members:
```

## Beam and shell elements

`Beam<Space, Dim, KinematicPolicy>` is the two-node Timoshenko beam in 2D and 3D, linear on a
local frame, with one section per integration point and a kinematic policy of
`kin::beam` {cite:p}`Timoshenko1921,Crisfield1991_NLFEA_Vol1`. `TimoshenkoBeam<N, Space>` is the
N-node isoparametric beam in 3D with small rotations: a full Lagrange basis for the axial
strain, curvatures and twist, and transverse shear tied at the N − 1 integration stations.
`Shell<NNodes, ...>` is the flat Mindlin–Reissner shell with 4, 9 or 16 nodes, MITC transverse
shear, a drilling penalty and one section per integration point
{cite:p}`bathe2014_FiniteElementProcedures`. `MITC4`, `MITC9` and `MITC16` name its three
variants.

```{doxygenclass} fall_n::elem::Beam
:members:
```

```{doxygenclass} fall_n::elem::TimoshenkoBeam
:members:
```

```{doxygenclass} fall_n::elem::Shell
:members:
```

```{doxygentypedef} fall_n::elem::MITC4
```

```{doxygentypedef} fall_n::elem::MITC9
```

```{doxygentypedef} fall_n::elem::MITC16
```

## Material points of an element

An element keeps its material points in one set (`points()`), with the state of all of them, and
shows them to a reader as views that own nothing. `HostedPoint` is the view of a point of a
continuum element at one of its displacements: its strain, its stress and tangent, its fields
and the integration point where it sits. `HostedPoints` is the range of those views in the
order of the quadrature rule. `HostedSection` is the view of a section of a beam or shell
element, whose law maps generalized strains to stress resultants.

```{doxygenclass} fall_n::elem::HostedPoint
:members:
```

```{doxygenclass} fall_n::elem::HostedPoints
:members:
```

```{doxygenclass} fall_n::elem::HostedSection
:members:
```

## Frame models

A `fall_n::FrameModel<3>` stores its frame and shell elements as `fall_n::Element<3>`, the
handle that any model of mixed elements uses ({doc}`fall_n`). `FrameBuilder` makes the
elements of a structural model from the physical groups of a `fall_n::Domain`: each group name
is registered with a frame or a shell material, and `build_elements` makes one element per cell
of the group. By default the frame element is `Beam` with corotational kinematics and the shell
element is `MITC4`. `PointSnapshot` copies the state of one integration point, and
`experimental` tells whether an element uses an experimental
formulation.

```{doxygenclass} fall_n::elem::FrameBuilder
:members:
```

```{doxygenstruct} fall_n::elem::PointSnapshot
:members:
```

```{doxygenfunction} fall_n::elem::experimental(const Element<dim> &handle) noexcept
```

```{doxygenfunction} fall_n::elem::experimental(const E&) noexcept
```

## Models that list their element types

`Model<E1, E2>` keeps its elements in an `ElementBlocks`, one contiguous block per type.
As a range the container gives one `ElementRef` per element, in the order in which the elements
came, and `block<E>()` gives those of one type. The reference has the members that a model and its
readers use. Those that a model needs from every element, such as `add_mass`, exist when every type
of the list has them. `AssemblyOrder` is the order in which the model adds the contributions of
its elements to a global vector or matrix.

```{doxygenenum} fall_n::elem::AssemblyOrder
```

```{doxygenclass} fall_n::elem::ElementBlocks
:members:
```

```{doxygenclass} fall_n::elem::ElementRef
:members:
```

## Mass and output records

`Lumping` chooses the form of the mass matrix that an element assembles in `add_mass`:
consistent, row-sum lumped or nodal lumped {cite:p}`Hughes2000_FEMlinearStaticDynamic`.
`PointRecord` is the owned copy of the state of one integration point that an element returns
from `fields(u)` for output: the stress, the strain, the `mat::FieldSnapshot` of the fields that
the library names and, in a `mat::FieldSink`, the fields that the law writes under any other
name. It holds all of them by value.

```{doxygenenum} fall_n::elem::Lumping
```

`RotaryInertia` chooses the inertia of the rotations of a beam or of a shell in the lumped mass of
an explicit analysis:

```{doxygenenum} fall_n::elem::RotaryInertia
```

```{doxygenfunction} fall_n::elem::is_lumped
```

```{doxygenstruct} fall_n::elem::PointRecord
:members:
```

## Residual terms

A `ResidualTerm` is an object that contributes to the residual and to the tangent of a model
through five operations: `add_K`, `add_internal_force`, `add_K_T`, `commit` and `revert`. A
finite element is a residual term bound to a mesh cell ({doc}`fall_n`). A tie between two
bodies, a weak boundary condition or a term on the face between two cells is a residual term
without a cell of its own. `Term`, declared with the concept in `<fall_n/elem/Term.hh>`, is the
type-erased handle in which a model keeps such terms. The terms without a cell that the library
ships are the penalty ties `rc::RebarTie` and `rc::DofTie` ({doc}`rc`) and
`xfem::EnrichedRebarTie` ({doc}`xfem`).

```{doxygenconcept} fall_n::elem::ResidualTerm
```

```{doxygenclass} fall_n::elem::Term
:members:
```

A term that touches unknowns by name reads their indices from the map of the model, with one
more operation, `index_dofs(map)`.

```{doxygenconcept} fall_n::elem::DofIndexing
```

A term that lists the unknowns that it couples has room in the matrices of the model from the
start. The ties of the library do. The entries of a term without lists are allocated one by one
when they are inserted.

```{doxygenconcept} fall_n::elem::DofCoupling
```

An element that takes the history of another element of its type passes it along when a state
moves between two models (`fall_n::transfer_state`).

```{doxygenconcept} fall_n::elem::HistoryTaking
```

## Accepted state

An element or a term lists the fields that it keeps between steps in a member `each_variable`. A
`SavedState` holds those of a sequence of them, and `Model::checkpoint` and the restart file of an
analysis are made of it ({doc}`../../explanation/state`).

```{doxygenconcept} fall_n::elem::StateListing
```

```{doxygenclass} fall_n::elem::SavedState
:members:
```

```{doxygenclass} fall_n::elem::StateReader
:members:
```

```{doxygenconcept} fall_n::elem::StateSaving
```

```{doxygenconcept} fall_n::elem::StateLoading
```

## Fields

The unknowns of the elements of the library on a node, as fields of the `fall_n::DofMap` of the
model.

```{doxygenstruct} fall_n::elem::Displacement
:members:
```

```{doxygenstruct} fall_n::elem::Rotation
:members:
```

## Capabilities

Beyond the protocol of `fall_n::FiniteElement`, an element type may model optional
capabilities, each named by a concept. `fall_n::Element` forwards a member when the held
element models the concept that names it, `fall_n::Model` calls it on the elements
that have it, and the exporters and step triggers read it. Each concept tests a mutable lvalue
of the element type, so a caller that holds a const element passes the const-qualified type.

```{doxygenconcept} fall_n::elem::KernelEvaluating
```

```{doxygenconcept} fall_n::elem::Gathering
```

```{doxygenconcept} fall_n::elem::ForceEvaluating
```

```{doxygenconcept} fall_n::elem::TangentEvaluating
```

```{doxygenconcept} fall_n::elem::DofIndexed
```

```{doxygenconcept} fall_n::elem::MassAssembling
```

```{doxygenconcept} fall_n::elem::MassLumping
```

```{doxygenconcept} fall_n::elem::GeometricAssembling
```

```{doxygenconcept} fall_n::elem::BodyLoadable
```

```{doxygenconcept} fall_n::elem::Inertial
```

```{doxygenconcept} fall_n::elem::DensitySettable
```

```{doxygenconcept} fall_n::elem::LumpingReadable
```

```{doxygenconcept} fall_n::elem::LumpingSettable
```

```{doxygenconcept} fall_n::elem::InertiaSettable
```

```{doxygenconcept} fall_n::elem::FieldReporting
```

```{doxygenconcept} fall_n::elem::StressReporting
```

```{doxygenconcept} fall_n::elem::MaterialPointed
```

```{doxygenconcept} fall_n::elem::Sectioned
```

```{doxygenconcept} fall_n::elem::SectionReporting
```

```{doxygenconcept} fall_n::elem::DemandReporting
```

```{doxygenconcept} fall_n::elem::DisplacementSource
```

```{doxygenconcept} fall_n::elem::CellBound
```

```{doxygenconcept} fall_n::elem::Grouped
```

```{doxygenconcept} fall_n::elem::Dimensional
```

```{doxygenconcept} fall_n::elem::Experimental
```
