# fall_n: model, analyses and errors

The root namespace `fall_n` holds the most used nouns of the library: the discretized domain,
the map of the unknowns and the nodes of a model, the type-erased material and element handles
with the element concept, the discrete model, the analyses, the error type and the
version. Each root header belongs to the layer of the layer table of {doc}`../../dev/style` that
matches its role: `Domain.hh`, `DofMap.hh` and `Node.hh` to `mesh` (6), `Material.hh` to `mat`
(9), `Element.hh` and `FiniteElement.hh` to `elem` (11), `Model.hh` to the model layer (13), the
analyses to `solve` (14), and `Error.hh` and `version.hh` to `util` (0), so that every
layer may include them. A program
includes one header per type (`<fall_n/Model.hh>`) or the umbrella `<fall_n/fall_n.hh>`, which
also includes the umbrellas of `util`, `petsc`, `math`, `gauss`, `geom`, `mesh`, `bc`, `kin`,
`mat`, `elem`, `solve` and `io`. The namespaces `rc`, `xfem`, `fe2` and `optim` have their own
umbrellas and are included apart. {doc}`../../explanation/architecture` explains how the
pieces fit.

## Domain

`Domain<dim>` is the discretized region Ω_h = ∪_e Ω_e of a body: its geometric vertices, its
cells with their integration points, named groups of face cells and the `mesh::Plex` that holds
the incidence graph of cells and vertices {cite:p}`KnepleyKarpeev2009_DMPlex`. Vertices and
cells are added in any order, and `build()` binds the cells and assembles the plex. A domain has
no unknowns.

```{doxygenclass} fall_n::Domain
:members:
```

## The unknowns and the nodes

`DofMap` holds the unknowns of a model on the nodes of its mesh: the fields that each node
carries, the constrained components and the indices in the vectors of the model. A model owns
one, `Model::dof_map()`, so several models share a domain
({doc}`../../adr/0026-the-unknowns-belong-to-the-model`). A field is a type that models
`mesh::Field` ({doc}`mesh`). `elem::Displacement` and `elem::Rotation` ({doc}`elem`) and
`xfem::EnrichedDisplacement` ({doc}`xfem`) are those of the library.

`Node<Dim>` is a vertex seen from one model: its position with the unknowns that the model
carries there. `Model::node(id)` gives one and `Model::nodes()` all of them. It is a view of two
pointers and stores nothing.

```{doxygenclass} fall_n::DofMap
:members:
```

```{doxygenclass} fall_n::Node
:members:
```

## Materials

`Material<Space>` holds one constitutive law behind a virtual interface
{cite:p}`Cleeland1997_ExternalPolymorphism,Iglberger2023_DesignPrinciplesCpp`. Built from a law
(`Material{law}`), it deduces its constitutive space. It is immutable and keeps no state, so a
copy is the same material and shares the law. The state belongs to the points that the material
makes: `points(n, host)` for an element or a section, and `point()` for a point on its own. The
laws and the points are in {doc}`mat`.

```{doxygenclass} fall_n::Material
:members:
```

```{doxygenfunction} fall_n::mixed_points
```

## Elements

The concept `FiniteElement` states what `Model` and the analyses require of an element type:
topology queries, the declaration of the degrees of freedom of its nodes, the assembly of K,
f_int and K_T into PETSc objects, and the commit and revert of the material state
{cite:p}`PETScUsersManual2026`. The kinematic operators, the material points and the output
stay out of the protocol. Optional capabilities are the concepts of {doc}`elem`.
`Element<dim>` holds any `FiniteElement` of a dimension by value behind a virtual interface, for
a model that mixes element types, and gives back the held element by its type (`as<T>()`). {doc}`../../guides/add-element` shows how to write an element type.

```{doxygenconcept} fall_n::FiniteElement
```

```{doxygenclass} fall_n::Element
:members:
```

## Model

`Model<ElementType>` is the discrete model: the elements on a `Domain`, their constraints and
loads, and the PETSc section, vectors and matrix on the DMPlex of the domain
{cite:p}`KnepleyKarpeev2009_DMPlex`. The element type gives the spatial dimension and the
constitutive space, and each node has the fields that its elements declare. A model of
`Element<dim>` mixes element types, and `FrameModel<dim>` is its name in a program of frames and
shells. `fix` sets degrees of freedom to zero, `prescribe` sets them to a value, one by one, by
position or by field, and `add_load` adds a nodal force, with the node selectors of {doc}`bc`. `add_body_force` adds a force per volume on
every element and `add_self_weight` the weight of the elements. `load_case` gives the handle
of a load case with a name, the nested class `Model::LoadCase` listed with the members below,
which adds loads to that case. `ModelCheckpoint` is the copy of the state that a failed
step rolls back to and that a restart file holds, and `ModelState` a copy of the solved state without PETSc handles.

```{doxygenclass} fall_n::Model
:members:
```

```{doxygentypedef} fall_n::FrameModel
```

```{doxygenstruct} fall_n::ModelCheckpoint
:members:
```

```{doxygenstruct} fall_n::ModelState
:members:
```

`transfer_state` passes the accepted state of one model to another whose discretization
differs, such as a model with one more crack plane or with the elements of the next construction
stage.

```{doxygenfunction} fall_n::transfer_state
```

```{doxygenstruct} fall_n::TransferReport
:members:
```

## Analyses

`LinearAnalysis` assembles K and the load vector on the free degrees of freedom and solves
K u = f with a PETSc KSP, by default a direct LU factorization. `NonlinearAnalysis` solves
R(u) = f_int(u) − f_ext = 0 with a PETSc SNES, in one step or in increments of a control
parameter p ∈ [0, 1], with bisection, adaptive increments, predictors and a list of solver
profiles, and records each step in a `solve::StepReport` {cite:p}`Crisfield1991_NLFEA_Vol1`.
`DynamicAnalysis` integrates M ü + C u̇ + f_int(u) = f_ext(t) with the second-order interface of
PETSc TS, by default the generalized-α method (TSALPHA2), with viscous damping, uniform base
excitations, observers and step directors {cite:p}`Hughes2000_FEMlinearStaticDynamic`.
`ExplicitAnalysis` integrates M_L ü + f_int(u) = f_ext(t) by central differences with the
lumped mass M_L of the problem, without a system to solve and with a step size bounded by
2/ω_max. `ModalAnalysis` finds the modes of K φ = ω² M φ of lowest frequency with SLEPc, with
their participation factors and effective masses, for the unloaded structure or at its
accepted state. `BucklingAnalysis` finds the load factors at which a combination of loads makes
the elastic structure lose its stability, also with SLEPc. Each
analysis is built in place from a model, deduces its template argument from it, and keeps its
address, so the model must outlive it. The steps, profiles, observers and damping models that
they take are in {doc}`solve`.

```{doxygenclass} fall_n::LinearAnalysis
:members:
```

```{doxygenclass} fall_n::NonlinearAnalysis
:members:
```

```{doxygenclass} fall_n::DynamicAnalysis
:members:
```

```{doxygenclass} fall_n::ExplicitAnalysis
:members:
```

```{doxygenclass} fall_n::ModalAnalysis
:members:
```

```{doxygenclass} fall_n::BucklingAnalysis
:members:
```

## Errors

`Error` is the exception that fall_n throws. Its `kind()` tells an invalid input from a misuse
of the interface, an unsupported combination, a file that cannot be read or written, a failed
PETSc call (`petsc::Error`) or a trial state outside the domain of a material (`DomainError`).
A `DomainError` thrown inside a SNES callback is reported to SNES as a domain error, and
nothing has been committed, so the global solver can shorten the step and retry ({doc}`petsc`).

```{doxygenclass} fall_n::Error
:members:
```

```{doxygenenum} fall_n::ErrorKind
```

```{doxygenclass} fall_n::DomainError
:members:
```

## Version

CMake generates `<fall_n/version.hh>` from the version of the project. It defines the macros
`FALL_N_VERSION_MAJOR`, `FALL_N_VERSION_MINOR` and `FALL_N_VERSION_PATCH`, the macro
`FALL_N_VERSION` (10000 major + 100 minor + patch, for comparisons in `#if`) and the function
`fall_n::version()`, which returns the version as `"major.minor.patch"`. The header is
generated in the build tree, so it does not appear in the Doxygen index. The test `api.version`
checks that the function and the macros agree:

```{literalinclude} ../../../tests/api/version.cpp
:language: cpp
:start-after: "#include <string>"
```
