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

## What to expect of the numbers

The displacements of one rank and of several agree to rounding times the conditioning of the
problem, or to the tolerance of an iterative solver. They are not the same bits, because the sums
are made in another order. A run on one rank gives the same bits as always.
