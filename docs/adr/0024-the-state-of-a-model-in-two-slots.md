# ADR 0024 — The state of a model in two slots

**Status:** proposed

## Context

A model kept one displacement vector, and the analyses wrote it from outside with a private
`sync_model` in three situations that a reader could not tell apart: after an accepted step,
after a step that converged and was not committed (`solve::CommitRule::manual`, which the
two-scale iteration uses), and with the failed iterate just before the failure callback ran. The
material history had two slots already, committed and trial, inside every point. So half of the
trial state of a model lived in the model and the other half in the vector of a solver, and an
output written after a rejected step could show it.

The lift of the unknowns to the field that the elements read, a scatter plus the prescribed
values, was written thirteen times in the four analyses.

## Decision

A model hosts its state in two slots, as a material point does.

- `Model::displacement()` is the accepted displacement. Only `commit` and `restore` write it.
- `Model::trial_displacement()` is the trial displacement: the field at which the model was
  evaluated last through its unknowns, or the one that `Model::set_trial(u)` left without
  evaluating. Without a trial it is the accepted displacement.
- The operations of a model on its unknowns write the trial slot: `add_internal_force(u, f)` and
  `add_K_T(u, K)` with `petsc::Unknowns` lift `u` into it and sum the terms there. The lift is
  written once, in `Model`.
- `commit(u)` accepts the unknowns it is given, whatever was evaluated last: the displacement
  and the history of the elements and of the terms are accepted together. `revert()` discards
  the trial displacement and the trial history, and does not undo a commit.
- A commit exchanges the two slots without copying them, and without changing a handle. A
  handle taken from `displacement()` must stay the accepted vector for the life of the model,
  because exporters and recorders keep one, so the two `Vec` stay where they are and exchange
  the arrays under them (`VecPlaceArray` and `VecResetArray`, in `petsc::detail::FieldPair`).
  For a vector type without that exchange the trial field is copied into the accepted one.
- Every evaluation through the unknowns lifts them into the trial slot, as each analysis
  did into a work vector before. The model keeps no record of the vector it lifted. Telling
  that a vector of a solver did not change needs the object state of PETSc, which
  `petsc/private/petscimpl.h` declares, and the public headers of PETSc 3.22 do not reach
  that header.
- An analysis hands an accepted step to its model: committed with
  `solve::CommitRule::automatic`, and left as the trial state with `manual`. `LinearAnalysis` has
  the rule too and commits by default.

## Consequences

- **Easier:** a step that an analysis rejected, or has not committed, never shows in
  `displacement()`, so every output reads accepted states.
- **Easier:** the analyses lose `sync_model` and their copies of the lift, and each evaluation
  stops borrowing two work vectors from the DM.
- **Easier:** a reader that wants the configuration of a converged step before its commit, as
  `fe2::BeamBridge` does between the iterations of the two scales, asks for it by name.
- **Harder:** a program that read the result of an uncommitted step in `displacement()` reads
  `trial_displacement()` instead.
- **Changes behaviour:** `LinearAnalysis` commits its solution, so a law with memory has its
  history committed at the linear solution. It left the displacement in the model and the
  history untouched. `solve::CommitRule::manual` keeps the solution as the trial state.
- **Changes behaviour:** after a dynamic run that diverged, and after a failed
  `NonlinearAnalysis::solve()`, `displacement()` shows the last accepted state. The state at
  which the run stopped is the trial displacement, or is discarded with the trial history.
- A model holds two more fields, the trial displacement and the work field of the internal
  force.
- A pointer to the entries of `displacement()` or of `trial_displacement()`, taken with
  `VecGetArray` or `VecGetArrayRead`, must be returned before a commit: the memory under it
  changes hands.

## Alternatives considered

- **Only the accepted displacement in the model.** The trial displacement would live in the
  vector of the solver and be passed to whoever needs it. Rejected by the author: the trial
  state would be split between the model and the solver.
- **One slot with a second accessor for the accepted state.** Rejected: an output would still
  show a rejected step unless every reader chose the right accessor.
- **Swap the two vectors at a commit.** No copy, and every handle of `displacement()` taken
  before the commit would silently name the stale vector.
- **Copy the trial field into the accepted one at a commit.** One pass over the field per
  accepted step. Rejected by the author: the exchange of arrays keeps the handle and costs
  nothing. It stays as the fallback for a vector type that cannot exchange its array.
- **The exchange or the copy as a policy of `Model`.** Rejected: the exchange is the better one
  wherever it exists, so there is nothing for a program to choose, and one more template
  parameter would show in the signature of every model.
- **`LinearAnalysis` never commits.** Rejected by the author as the default: a program reads
  the result of a linear analysis in `displacement()`. It stays available as the manual rule.
