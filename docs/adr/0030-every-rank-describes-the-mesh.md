# ADR 0030 — Every rank describes the mesh and keeps its part

**Status:** accepted

## Context

Until 0.2 a domain lived on one rank, and `Domain::build` threw on a communicator with more. A
model on several ranks needs an answer to five questions: how the mesh reaches each rank, what a
program writes, what a reading returns when its node lives elsewhere, which linear solver serves,
and what a two-scale analysis divides.

`DMPlexDistribute` divides a mesh that one rank holds. A probe on PETSc 3.24 found that it does not
take the plex of the library when the mesh has two-node cells or 27-node hexahedra: the plex is
not interpolated, and it lists all the nodes of a cell as its cone.

## Decision

- **The mesh.** Every rank describes the whole mesh with the same calls, and `Domain::build` keeps
  its cells and the nodes that they touch. The cells are divided by the bisection of their centers
  (`mesh::bisect_centers`), or as the program says (`Domain::set_partition`). A domain lives on one
  rank unless it is given a communicator.
- **The program.** It names nodes with the ids of the whole mesh and makes the same calls on every
  rank. A call for a node of another rank does nothing. An id that no rank has is an error. The
  constraints of a node pass to the ranks that share it, and a load counts once, on the rank that
  owns the node.
- **An error of one rank is an error of all.** An exception in an element or in a term reaches every
  rank at the end of the operation, so none waits for a message that will not come.
- **Readings.** A query, a recorder, a tracker or an exporter covers the whole model and gives the
  same value on every rank, so a trigger stops them all at the same step. With
  `petsc::Scope::this_rank` it covers the part of the calling rank and does not communicate.
- **The linear solver.** The default profile factorizes: with MUMPS when PETSc has it, and with a
  whole factorization on every rank when it does not. `solve::Profile::newton_gmres_gamg` is the
  iterative choice. The multigrid needs the rigid motions of the problem
  (`solve::RigidMotionListing`): without them it reaches 1000 iterations on two ranks with 1200
  unknowns.
- **Two scales.** `fe2::RankExecutor` divides the local models. Every rank holds the whole macro
  model and solves it, and the ranks exchange the section laws after each pass. The macro model may
  be divided too, with each local model on the rank of its element.

## Consequences

- **Easier:** a program of one rank runs on several with one change, the communicator of its domain.
- **Easier:** the two paths of the Newton iteration are one with a direct solver, also in a
  softening model, and the results agree to the tolerance of the solver.
- **Easier:** with the whole macro model on every rank the two-scale analysis gives the same bits on
  equal machines, and the division does not follow the place of the sites.
- **Harder:** every rank holds the description of the whole mesh until `build`.
- **Harder:** a reading is collective by default. A rank that skips it makes the others wait.
- **Harder:** without MUMPS the factorization does not scale, and only the assembly does.
- **Harder:** a macro model that does not fit in one rank needs its division, whose results agree to
  a tolerance.

## Alternatives considered

- **One rank reads the mesh and PETSc divides it.** The other ranks hold only their part. Rejected:
  it fails on the cells named above, and an interpolated plex would change the numbering of the
  unknowns on one rank.
- **Each rank describes its part.** It has no limit of size. Rejected as the first form: the program
  would divide its mesh and name the shared nodes. It can come next to this one.
- **A reading covers the calling rank by default.** No communication. Rejected as the default: every
  program would write its own sums, and a trigger could stop one rank and not the others.
- **An iterative solver by default.** It scales. Rejected: the tangent of a softening model is not
  positive definite, and the method may not converge where a factorization does.
- **The macro model divided by default.** Rejected: it is small in the problems of the library, and
  the sites of one zone would fall on one rank.
