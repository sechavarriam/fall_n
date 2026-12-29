# fall_n::mesh

`fall_n::mesh` holds the cells of a mesh bound to their nodes, the owner of the PETSc DMPlex
that stores the mesh topology, the storage of the degree-of-freedom indices of a node, the
reader of Gmsh MSH files and the generators of box and building meshes. It is layer 6 of the
layer table of {doc}`../../dev/style`, the layer that also holds the root types
`fall_n::Domain` and `fall_n::Node` ({doc}`fall_n`). The umbrella header is
`<fall_n/mesh.hh>`.

## Cells

`Lagrange`, `Spectral`, `Serendipity` and `Simplex` bind a reference cell of {doc}`geom` to the
positions of its nodes and map it into the physical space as x(ξ) = Σ_a N_a(ξ) x_a
{cite:p}`Hughes2000_FEMlinearStaticDynamic`. `Spectral` is an alias of `BoundCell`, which does so
for any reference cell, one of a program included. `Cell<dim>` erases the type of a bound cell
together with its quadrature rule of {doc}`gauss`, and adds its integration points, its plex
id and its physical group {cite:p}`Cleeland1997_ExternalPolymorphism`. A `fall_n::Domain`
stores its cells as `Cell` values, so one domain mixes cell families. The concepts
`Parametric`, `Manifold`, `Faceted`, `FaceTyped`, `Latticed` and `BasisMapped` describe what a
bound cell type declares. The bound cells have the same members (the serendipity and simplex
cells add `degree`), so only `Cell` is rendered with its members below.

```{doxygenclass} fall_n::mesh::Cell
:members:
```

```{doxygenclass} fall_n::mesh::Lagrange
```

```{doxygentypedef} fall_n::mesh::Spectral
```

```{doxygenclass} fall_n::mesh::BoundCell
```

```{doxygenclass} fall_n::mesh::Serendipity
```

```{doxygenclass} fall_n::mesh::Simplex
```

`Domain::face_sides` gives the cells that a face of a group bounds, each as a `FaceSide`.

```{doxygenstruct} fall_n::mesh::FaceSide
:members:
```

```{doxygenconcept} fall_n::mesh::Parametric
```

```{doxygenconcept} fall_n::mesh::Manifold
```

```{doxygenconcept} fall_n::mesh::Faceted
```

```{doxygenconcept} fall_n::mesh::FaceTyped
```

```{doxygenconcept} fall_n::mesh::Latticed
```

```{doxygenconcept} fall_n::mesh::BasisMapped
```

### Size of a cell

Lengths that describe the size of a cell, from its nodes and its Jacobian. The band sources of
`fall_n::mat` use them.

```{doxygenfunction} fall_n::mesh::extent_along
```

```{doxygenfunction} fall_n::mesh::largest_side
```

```{doxygenfunction} fall_n::mesh::equivalent_side
```

## Topology and fields of unknowns

`Plex` owns the PETSc DMPlex that stores the incidence graph of the cells and vertices of a
domain, with labels and without coordinates {cite:p}`KnepleyKarpeev2009_DMPlex`.
`Domain::build` fills it, and the `fall_n::DofMap` of each model lays its unknowns out on a clone
of it with a PetscSection. A node carries fields of unknowns, types that model `Field`, and
`DofRange` is the range of the indices of one of them.

```{doxygenconcept} fall_n::mesh::Field
```

```{doxygenfunction} fall_n::mesh::field_order
```

```{doxygentypedef} fall_n::mesh::DofRange
```

```{doxygenclass} fall_n::mesh::Plex
:members:
```

## Gmsh reader

`msh::DomainBuilder` fills a three-dimensional `fall_n::Domain` from a Gmsh MSH 4.1 ASCII
file. It adds a vertex per node, a volume cell per element of each three-dimensional block and
a boundary cell per element of each two-dimensional block, labels them with the names of
their physical groups and builds the DMPlex topology. `msh::CellType` lists the element-type
codes of the format. The supported files are described in {doc}`../formats`.

```{doxygenclass} fall_n::mesh::msh::DomainBuilder
:members:
```

```{doxygenenum} fall_n::mesh::msh::CellType
```

## Partition among ranks

A `fall_n::Domain` on several ranks gives each cell to one of them ({doc}`../../guides/ranks`).
`bisect_centers` is the partition that it uses when the program gives none, a recursive bisection of
the centers of the cells {cite:p}`BergerBokhari1987_PartitioningStrategy`.

```{doxygenfunction} fall_n::mesh::bisect_centers
```

## Mesh generators

`make_box` builds the `Domain<3>` of a structured hexahedral box, such as the volume of a beam
segment, from a `BoxSpec`, and returns it with the `BoxGrid` that indexes its nodes. `Hex`
selects the cell kind (Hex8, Hex20, Hex27). `make_box<C>` takes instead a cell type that models
`BoxCell`, such as `Spectral<3, 5, 5, 5>`. `BiasEnd` names the end toward which the longitudinal
levels cluster, and `BoxFace` the faces of the box. The axis helpers `split_axis`, `bias_axis`,
`refine_axis`, `check_axis` and `find_interval` build and query the levels of one axis.
`make_building` builds a frame building from a `BuildingSpec`: column and beam line cells of
kind `FrameCell`, optional slab quadrilaterals and an optional plan cutout for L-shaped and
setback plans. `add_self_weight` adds the self-weight of the members as lumped
nodal loads computed from the grid and the member sizes. `Model::add_self_weight` takes the
weight from the elements of any model.

```{doxygenfunction} fall_n::mesh::make_box(const BoxSpec &spec, MPI_Comm comm)
```

```{doxygenfunction} fall_n::mesh::make_box<C>(const BoxSpec &spec, MPI_Comm comm)
```

```{doxygenconcept} fall_n::mesh::BoxCell
```

```{doxygenstruct} fall_n::mesh::BoxSpec
:members:
```

```{doxygenstruct} fall_n::mesh::BoxGrid
:members:
```

```{doxygenenum} fall_n::mesh::Hex
```

```{doxygenenum} fall_n::mesh::BoxFace
```

```{doxygenfunction} fall_n::mesh::make_building
```

```{doxygenstruct} fall_n::mesh::BuildingSpec
:members:
```

```{doxygenstruct} fall_n::mesh::BuildingGrid
:members:
```

```{doxygenenum} fall_n::mesh::FrameCell
```

```{doxygenfunction} fall_n::mesh::add_self_weight
```

```{doxygenstruct} fall_n::mesh::SelfWeightSpec
:members:
```
