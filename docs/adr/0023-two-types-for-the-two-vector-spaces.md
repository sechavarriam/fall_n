# ADR 0023 — Two types for the two vector spaces of a model

**Status:** proposed

## Context

A discrete model works with vectors of two layouts. The unknowns have one entry per free
degree of freedom, each owned by one rank: a solver works in that space, and the residual and
the external force live in it too. The field that an element reads has one entry per degree of
freedom that a rank sees, the constrained ones with their prescribed values and the ghosts
included. PETSc calls them the global and the local vector of a DM and gives both the type
`Vec`.

Every signature of the library took a `Vec`, and the name of a parameter was the only thing
that said which of the two it expected. Passing one for the other compiles, and on one rank
without constraints the two even have the same size. The case that forced the question was the
commit: a discrete problem accepts a converged state given by its unknowns, `commit(u)`, and a
residual term commits its history at the field it reads, `commit(u_local)`. `Model` is both, and
with one type the two operations had the same signature.

## Decision

The two spaces are two types, in `<fall_n/petsc/vec.hh>`.

- `petsc::Unknowns` is a vector with one entry per unknown, and `petsc::DofField` a vector with
  one entry per degree of freedom. Each is a handle that owns nothing, with a move-only owner,
  `petsc::OwnedUnknowns` and `petsc::OwnedDofField`.
- A handle is built from a raw `Vec` only explicitly, converts to `Vec` implicitly for the
  PETSc C API, and cannot be built from a vector of the other space, from its owner or from a
  `petsc::DMLocalVector`.
- Vectors take their type where they are made: `petsc::make_unknowns`, `petsc::make_dof_field`,
  `petsc::duplicate`, the vectors of `Model`, the lease `petsc::DMLocalVector`, and the
  `make_vector` of an analysis. A raw `Vec` remains where PETSc hands one to a callback of
  SNES, TS or TAO, and takes its type there.
- `petsc::to_dof_field` and `petsc::to_unknowns` pass a vector from one space to the other.
  Each takes one direction.
- Elements, terms, element criteria and the readers of `io` take `petsc::DofField`. Analyses,
  continuation engines, control laws and monitors take `petsc::Unknowns`. The concepts ask for
  the member with the handle type, so a member that kept a raw `Vec` does not model them.
- An operation that exists in both spaces is overloaded on the two types.

## Consequences

- **Easier:** a vector of one space where the other is expected does not compile, in the
  library and in a program that uses it.
- **Easier:** `Model` can offer `commit` to an analysis, on the unknowns, and to a model that
  sums it as a term, on the field, without one hiding the other.
- **Easier:** with more than one rank the two spaces differ in ownership as well as in
  layout, and the types already say which one a function takes.
- **Harder:** an element, a term, a criterion or a control law written for 0.2 changes the
  type of its vector parameters. A required member with a raw `Vec` fails the concept, and
  `Model` rejects with a message an element whose optional member kept one.
- **Harder:** a vector made by a raw PETSc call needs an explicit `petsc::Unknowns{v}` or
  `petsc::DofField{v}` before the library takes it. That line is where a program states the
  space of the vector, and nothing checks the statement.
- `solve::ArcLength` and `fe2::ContinuumLocal` keep raw handles for the vectors they manage by
  hand and give them their type where they meet the model. The augmented vectors of
  `solve::bordered`, with the load factor after the unknowns, belong to neither space and stay
  `petsc::OwnedVec`.

## Alternatives considered

- **`commit` takes the unknowns and `Model` stops modelling `elem::ResidualTerm`.** The
  smallest change. Rejected by the author: the confusion of the two spaces stays possible
  everywhere else.
- **Two verbs, `commit` on the field and `accept` on the unknowns.** Rejected: two members
  would write the accepted state of a model, and the types would still not tell the spaces
  apart.
- **The names of PETSc, `GlobalVec` and `LocalVec`.** Rejected by the author in favour of names
  that say what a vector holds. `LocalField` was the first choice for the second type and gave
  way to `DofField`, because the naming rules keep `local` in a type name for the fine-scale
  model of `fe2`.
- **One overloaded `petsc::scatter`.** Rejected by the author: `to_dof_field` and `to_unknowns`
  say the destination without reading the types of the arguments.
