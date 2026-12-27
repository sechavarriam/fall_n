# ADR 0003 — Explicit commit / rollback / checkpoint state discipline

**Status:** accepted; refined by {doc}`0016-state-as-a-pair-and-stateless-laws`

## Context

Nonlinear structural analysis routinely takes steps that fail: a load increment
diverges, a softening material sits on a limit point, an arc-length corrector
overshoots. Recovery means retrying the step — bisected, regularized, or with a
different solver. That is only safe if the *previous* converged state is intact.
A constitutive law that writes plastic/damage history during a trial evaluation
corrupts the next step the moment a trial is rejected.

## Decision

Make state advance **explicit and reversible**. Constitutive and model state
move through a **trial → commit → rollback → checkpoint** chain:

- trial evaluations compute stress/tangent without touching committed history;
- `commit()` promotes trial state only when the surrounding step is accepted;
- `restore_checkpoint()` returns to the last accepted state on failure;
- `capture_checkpoint()` snapshots model + element state before a risky step.

Every constitutive law and the `Model<>` container implement this chain. The
nonlinear drivers rely on it to bisect, to switch Newton↔Levenberg–Marquardt,
and to run arc-length / energy continuation.

## Consequences

- **Easier:** solver robustness features compose freely — none of them can
  corrupt material history; a diverged solve is always recoverable.
- **Harder:** every stateful component must implement the chain (a real
  requirement on contributors, called out in {doc}`../explanation/state`); a
  checkpoint is an `O(model)` deep copy, so its placement on the hot path
  matters (a catalogued optimization target).

## Alternatives considered

- **Mutate-in-place and hope steps converge.** Rejected: the first rejected
  trial silently poisons the run.
- **Copy-on-write everywhere.** Rejected: the explicit chain makes the
  commit/rollback points visible and auditable, which matters for a code whose
  results back a thesis.
