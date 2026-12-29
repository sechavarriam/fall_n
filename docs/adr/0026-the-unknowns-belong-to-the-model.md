# ADR 0026 — The unknowns belong to the model

**Status:** accepted

## Context

A `fall_n::Domain` is geometry and topology, and in 0.2 it was also the place of the unknowns.
Every `Node` stored its number of degrees of freedom and their indices, the elements wrote them,
and `Model` laid out the PETSc section on the DM of the domain. Three things followed.

- **One model per domain.** A second model on the same domain replaced the section and the
  indices of the first.
- **The last element won.** An element set the number of unknowns of its nodes, so a node shared
  by a beam and a truss had six or three according to the order in which the two were created.
  With the truss last, the beam read indices that did not exist.
- **Positions instead of names.** The unknowns of a node were a count. A rotation was "components
  3 to 5", the enriched vector of a crack plane was "components 3 + 3p to 5 + 3p", and every
  reader repeated the arithmetic. An element with an unknown of another kind had no way to say
  so.

## Decision

The unknowns belong to the problem posed on the mesh, and the model owns their map.

- `fall_n::DofMap` says which fields each node carries, which components are constrained and the
  index of every unknown. `Model` owns one, on a clone of the DM of the domain, and the domain
  is only read. `Model::dof_map()` gives it.
- A field is a type that models `mesh::Field`: a name, a number of components and, optionally,
  its place among the fields of a node. The library gives `elem::Displacement<dim>`,
  `elem::Rotation<dim>` and `xfem::EnrichedDisplacement<dim>`. A program adds its own.
- A field may repeat on a node under an integer tag. The enriched vectors of a crack plane carry
  the id of the plane as their tag.
- A node is a vertex seen from one model. `Model::node(id)` returns a `fall_n::Node`, a view of
  the vertex and of the map with the position, the fields and the indices, and `Model::nodes()`
  goes through all of them. The domain has vertices alone, and a cell gives the ids and the
  positions of its nodes.
- An element declares the fields that it uses, `declare_dofs(map)`, and reads the indices of its
  unknowns once, `index_dofs(map)`. A node carries the union of what its elements declare,
  whatever their order.
- The section of the map has one PETSc field per field and tag, with its name, so the solver
  options of PETSc that split a system by fields find them.
- A term that touches unknowns by name offers `index_dofs(map)` too (`elem::DofIndexing`). The
  model calls it when the term is registered after `setup()`, or in `setup()`.
- `Model::fix<Field>(node)` and `Model::prescribe<Field>(node, component, value)` constrain a
  field by name, next to the operations by position, which stay.
- The hook of the constructors of `Model` that edited the domain before the numbering is
  removed. A program that needs an unknown that no element declares calls
  `model.dof_map().declare<Field>(node)` between the constructor and `setup()`.

- `fall_n::transfer_state(from, to)` passes the accepted state between two models whose
  discretizations differ. It pairs nodes by id, fields by name and tag, load cases by name and
  elements by the id of their cell. An element takes the history of its counterpart through the
  optional capability `elem::HistoryTaking`, and the report counts those that could not. It is a
  free function, so a program adds another rule, such as a projection between meshes, as an
  overload.

## Consequences

- **Easier:** any number of models share one domain, each with its own unknowns.
- **Easier:** a frame with pinned braces, or a wall with coupling beams, is one model whose
  elements may be created in any order.
- **Easier:** an element with a temperature, a pressure or an enrichment adds a type of three
  lines and nothing in the library.
- **Easier:** a state moves between two models field by field, which a rediscretization needs.
- **Easier:** a program that knows its fields at run time only, such as an interpreter or a
  graphical interface, finds them by name.
- **Easier:** a domain changes in `add_node`, `add_cell` and `build()` alone. Its const members
  change nothing, except the search of the sides of a face group.
- **Harder:** a program that read the unknowns of `domain.node(id)` asks the model for them.
- **Harder:** an element written for 0.2 changes two members. `declare_dofs()` takes the map and
  `index_dofs(map)` is new.
- **Harder:** `element.dofs()` before `Model::setup()` is a usage error, where 0.2 returned
  whatever the nodes held.
- **Changes behaviour:** a node shared by elements with different unknowns carries the union
  of them. In a model whose elements all use the same fields, every index and every matrix
  entry stays where it was.

## Alternatives considered

- **An error when the elements of a node disagree.** Rejected by the author: a pinned brace on a
  frame would need a second node and a tie.
- **The largest count of unknowns wins.** The smallest change. Rejected: a temperature and a
  rotation would share a position, and a transfer between models would still pair blocks by
  hand.
- **A field as a value with a name.** Closer to an interpreter. Rejected by the author: a
  misspelled name shows at run time, and two libraries could use one name with two sizes. The
  type carries the name, so a caller at run time can still use it.
- **The section on the DM of the domain, as before.** Rejected: one model per domain.
- **A transfer as a member of the model.** Easier to find. Rejected by the author: another rule
  of transfer would change `Model`.
- **A transfer of the unknowns alone.** Rejected by the author: a caller that forgets the second
  step gets a displaced model with virgin material and no notice.
- **A node stored in the domain without unknowns, next to the vertex.** Rejected: two objects for
  one position, and a name that would mean the mesh in one place and the problem in another.
