# Run a model on several MPI ranks

A program runs on several MPI ranks to divide the assembly, and with a parallel solver the
factorization, of one large model. Nothing changes for a program that does not ask for it: a
`fall_n::Domain` lives on one rank unless it is given a communicator with more.

## Ask for it

Give the domain the communicator, and describe the whole mesh on every rank, with the same calls
in the same order. `Domain::build` keeps the cells of its rank and the nodes that they touch.

```cpp
fall_n::petsc::Session session{argc, argv};
fall_n::Domain<3> domain{PETSC_COMM_WORLD};
mesh::msh::DomainBuilder{"dam.msh", domain}; // on every rank
```

`mesh::make_box` and `mesh::make_building` take the communicator as a second argument. From there on
the program is the one of a single rank, and every rank makes the same calls, with the ids that the
mesh was described with. The test `solve.ranks` solves each of its problems on one rank and on
several with the same function:

```{literalinclude} ../../tests/solve/ranks.cpp
:language: cpp
:start-at: /// Supports and loads of every kind
:end-before: mat::J2Plasticity<mat::Solid3D> plastic()
```

Start the program with `mpiexec -n 4 ./dam`.

## The rules

- **A call for a node that this rank does not have does nothing**, so the program needs no test of
  its own. An id that the mesh does not have on any rank is an error. `Model::has_node(id)` tells
  the two apart, and `Model::owns_node(id)` is true on exactly one rank, for a sum over the nodes.
- **Every rank makes every call.** `Model::setup`, the assembly and the analyses communicate, so a
  rank that skips one of them waits forever. `num_cells()`, `cells()`, `num_nodes()` and
  `vertices()` of the domain and the elements of the model are those of the rank.
  `Domain::num_global_cells()`, `Domain::num_global_nodes()` and `Domain::global_cell_index(i)`
  speak of the whole mesh.
- **The supports of a shared node are united.** A rank may constrain the nodes of the faces that it
  has, and `Model::setup` tells the ranks that share them. Two different values for one degree of
  freedom are an error on every rank.
- **A nodal load counts once.** Its owner adds it. The ranks that share the node must all have made
  the call, or `Model::setup` throws on every rank.
- **A term of your own goes to one rank**, one that has all the nodes that it touches.

## Which rank gets which cell

By default `mesh::bisect_centers` halves the mesh along its longest side until every rank has its
part. It reads only the centers of the cells, needs no library, and gives the same parts on every
platform. `Domain::set_cell_weights` gives it the cost of each cell when the cells differ, and
`Domain::set_partition` replaces it with a rank per cell. Both come before `Domain::build`.

A node on the boundary of two parts lives on both ranks, and the lowest of them owns it. No cell
is repeated.

## Choose the linear solver

The LU factorization of PETSc works on one rank. On several, the direct profiles of
`solve::Profile` use MUMPS when PETSc was built with it. Without it every rank factorizes the whole
matrix, with a message that says so: the assembly is still divided and the path of Newton is that
of one rank, but the factorization does not get faster.

For a large mesh of solids whose law does not soften, `solve::Profile::newton_gmres_gamg()` solves
with GMRES and algebraic multigrid:

```cpp
analysis.set_profiles({solve::Profile::newton_gmres_gamg()});
```

{doc}`solver-options` lists the profiles.

## Read the results

A reading of a model gives the same value on every rank. The queries of `io` (`io::translation`,
`io::reaction`, `io::nodal_dof_value`, `io::max_translation`, `io::max_component`), the recorders,
the trackers and the directors of `solve` take it from the rank that has it, so a condition that
stops an analysis stops it at the same step everywhere. Every rank makes the call:

```cpp
const Eigen::Vector3d u = io::translation(model, 120); // the same on every rank
const Eigen::VectorXd r = io::reaction(model, 3);      // of the elements of all the ranks
```

Each of them takes a `petsc::Scope` as its last argument. With `petsc::Scope::this_rank` a rank
reads its own part and nothing is communicated, which suits a program that makes thousands of
readings in a step and gathers them itself. A node that the rank does not have is then a usage
error, so ask first:

```cpp
if (model.owns_node(120)) {
    const Eigen::Vector3d u = io::translation(model, 120, petsc::Scope::this_rank);
}
```

An error reaches every rank. When an element, a term or a criterion throws on one rank, the others
throw as well, with the rank and the message of that one, so a step that a law refuses is cut or
undone everywhere. A callback of the program, such as an observer or a director of its own, has to
do the same: one that throws on a single rank leaves the others waiting, and `mpiexec` stops them
only when the program ends.

- **Text files** (those of `io::NodeRecorder` and `io::FiberRecorder`) are written once, by rank 0.
  An element is named by its place in the whole model, `Model::global_element_index(i)`, also in
  `solve::Trigger::element` and in the ranking of `io::DamageTracker`. That place is not an index
  into `model.elements()`, which holds the elements of the rank.
- **VTK files** are written in parts, one per rank, with `_r<rank>` before the extension. Rank 0
  adds a `.pvd` of the same name, and that is the file to open in ParaView. `io::vtk::Recorder`
  writes one `.pvd` with every time and every part. A nodal field that is projected from the
  integration points takes the points of all the ranks around a shared node, so it has no step at
  the border of two parts.
- **Messages.** `petsc::Session` leaves the progress messages to rank 0. The warnings and the
  errors of every rank are printed.

An observer attached to a model that every rank repeats on `PETSC_COMM_SELF` writes the same file
from all of them. Attach it on one rank.

## What to expect of the numbers

The displacements of one rank and of several agree to rounding times the conditioning of the
problem, or to the tolerance of an iterative solver. They are not the same bits, because the sums
are made in another order. A run on one rank gives the same bits as always.
