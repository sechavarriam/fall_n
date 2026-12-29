# ADR 0022 — A model is the sum of its residual terms

**Status:** accepted

## Context

The discrete problem that the library solves is fixed by three things: the residual, the
tangent and the commit of the history. In 0.2 that triplet was no object of the code. The loop
that sums the elements lived four times, in `LinearAnalysis`, `NonlinearAnalysis`,
`DynamicAnalysis` and `solve::ArcLength`, so every analysis knew what an element is. The two
longest copies had thirteen differences of behaviour between them.

A contribution that is no element, such as the penalty tie of an embedded bar to its host, had
no place in the model. It entered through hooks of each analysis: `set_residual_hook`,
`set_global_hook` and `set_jacobian_hook`. The residual hook of `DynamicAnalysis` had the name of
the one of `NonlinearAnalysis` and another meaning. Such a contribution was not part of a
checkpoint, and an analysis written later had to offer the hooks again.

The concept `fall_n::FiniteElement` asked for `add_K`, `add_internal_force`, `add_K_T`, `commit`
and `revert`, none of which is proper to a finite element, and for the nodes of a cell.

## Decision

A model is the sum of its residual terms, and the analyses ask the model.

- `elem::ResidualTerm` is the concept of what contributes to the residual and to the tangent:
  `add_K`, `add_internal_force`, `add_K_T`, `commit` and `revert` on local vectors of the DM. It
  adds and assembles nothing. A term decides by itself which degrees of freedom it touches.
- `fall_n::FiniteElement` is a residual term bound to a mesh cell: the same five operations,
  the topology of the cell and the declaration of its unknowns.
- `Model` models `elem::ResidualTerm`. `Model::add_internal_force` and `Model::add_K_T` sum the
  elements, gathered one after the other, evaluated in parallel and added in element order, and
  then the terms. The sum has the same bits for any number of threads.
- `Model::add_term` registers a term that is no element, kept in the type-erased handle
  `elem::Term`. `commit` and `revert` reach it and a checkpoint keeps its state.
- The penalty ties of the library, `rc::RebarTie`, `rc::DofTie` and `xfem::EnrichedRebarTie`,
  model the concept, so they are registered like any term written outside it.
- The analyses call the model and name no element. Their hooks are removed, without an adapter.

## Consequences

- **Easier:** an analysis written later needs the model and nothing else, and a contribution
  that is no element is written once for all of them.
- **Easier:** a term on the face between two cells, a weak boundary condition or a tie has the
  place that a method other than finite elements needs.
- **Easier:** a model can be a term of another model, which is what a two-scale analysis does
  with its local models.
- **Harder:** a program that set hooks on an analysis registers a term in the model instead.
- **Harder:** in `DynamicAnalysis` a term enters the Jacobian before the mass and the damping
  are added. A hook entered after them, so the last bit of an entry shared by a term and the
  mass may differ from 0.2. No program of the library set those hooks.
- **Harder:** a registered term costs one virtual call per operation. The elements keep their
  static dispatch.

## Alternatives considered

- **Keep the hooks and give them one meaning.** Rejected: the contribution stays outside the
  problem, outside the checkpoint, and every analysis repeats the hooks.
- **Keep the hooks as a layer over the terms during 0.3.** Rejected: two forms of the same
  thing through the whole version, one of them with two meanings.
- **Name the concept after a capability, `elem::Contributing`.** Rejected: a term is a kind of
  thing, as an element or a law is, and the concepts of kinds are nouns.
