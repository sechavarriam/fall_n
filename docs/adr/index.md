# Architecture Decision Records

An **Architecture Decision Record (ADR)** captures one significant design
decision: the context that forced it, the decision taken, its consequences, and
the alternatives that were considered and rejected. ADRs are immutable once
accepted — a decision that changes gets a *new* ADR that supersedes the old one,
so the history of the architecture is legible.

## Format

Each ADR follows the same short structure:

- **Status** — proposed / accepted / superseded.
- **Context** — the forces and constraints in play.
- **Decision** — what was chosen, stated in the active voice.
- **Consequences** — what becomes easier and what becomes harder.
- **Alternatives considered** — and why they were not taken.

## Writing a new ADR

Copy the next number, keep it short, and be honest about the trade-offs — an
ADR whose "Consequences" lists only benefits is not doing its job. Add the file
to the toctree below.

## Records

```{toctree}
:maxdepth: 1

0001-concepts-over-inheritance
0002-semantics-as-compile-time-metadata
0003-state-discipline
0004-header-first-self-contained
0005-type-erasure-boundaries
0006-petsc-raii
0007-local-solver-configuration
0008-reference-cell-quadrature
0009-materials-factory-seam
0010-validation-is-appendix
0011-three-written-records
0012-warnings-as-errors
0013-curated-api-reference
0014-admissibility-as-interface-concepts
0015-conventions-of-v0-1-0
0016-state-as-a-pair-and-stateless-laws
0017-points-typed-by-their-law
0018-host-context-from-a-source
0019-bar-kinematics-as-a-measure-of-the-stretch
0020-neutral-host-context-without-a-source
0021-failure-criteria-of-fibers-in-their-materials
0022-a-model-is-the-sum-of-its-residual-terms
0023-two-types-for-the-two-vector-spaces
0024-the-state-of-a-model-in-two-slots
0025-an-analysis-asks-its-problem-for-capabilities
0026-the-unknowns-belong-to-the-model
0027-one-handle-for-any-element
0028-a-closed-list-of-element-types
0029-the-history-of-points-as-a-value
0030-every-rank-describes-the-mesh
0031-a-restart-file-next-to-the-checkpoints
```
