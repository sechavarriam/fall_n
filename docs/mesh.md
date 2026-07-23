# Meshes and Gmsh import

`fall_n` reads Gmsh MSH files (format 4.1, ASCII) and builds a PETSc
DMPlex-backed `Domain`. The reader (`src/mesh/gmsh/ReadGmsh.hh`) locates each
MSH section by keyword and hands the block to a typed parser; the builder
(`GmshDomainBuilder`) then aggregates nodes and elements into the domain.

## Preconditions

:::{important}
The importer assumes **dense, 1-based node tags**. Node tag $t$ maps to
storage index $t-1$ (`GmshDomainBuilder::aggregate_nodes` adds vertices at
`nodeTag - 1`), and element connectivity is remapped the same way. The id→
pointer lookup tables are direct-address (sized `max_id + 1`), so **sparse or
very large tags cost proportional memory**. Export with contiguous, 1-based
numbering (the Gmsh default for a freshly meshed model).
:::

`minNodeTag` / `maxNodeTag` are parsed from the file but not validated against
the actual tags — a malformed header is not diagnosed.

## Supported subset

- Format: **MSH 4.1 ASCII** only. Binary MSH and legacy MSH 2.x are not
  supported.
- Element types with a fall_n↔Gmsh node permutation: hex8/hex20/hex27, tet4/
  tet10, tri3/tri6, quad4/quad8/quad9, and the corresponding lower-dimensional
  boundary facets. The permutations map Gmsh's local node numbering to
  fall_n's lexicographic ordering and are documented inline in
  `GmshDomainBuilder.hh` (they are correctness-critical: a wrong entry
  mis-assigns a shape function).

## Programmatic meshes

For simple geometries you do not need Gmsh. `PrismaticDomainBuilder` builds a
structured hex block (used by the FE² local submodels), and
`BuildingDomainBuilder` assembles multi-storey frames. These produce the same
`Domain` type as the Gmsh path.

## The domain

`Domain` owns the DMPlex, the vertices (geometric view) and the analysis
nodes. `link_geometry_to_elements()` binds the purely geometric view first
(so mapping and Jacobians do not depend on the analysis-node cache), and
`link_nodes_to_elements()` binds the analysis nodes. Both are parallelized
over the volume elements.
