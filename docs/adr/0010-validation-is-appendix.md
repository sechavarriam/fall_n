# ADR 0010 — The `validation/` tree is a thesis-campaign appendix, not public API

**Status:** superseded by {doc}`0015-conventions-of-v0-1-0`

## Context

`src/validation/` holds the reduced RC-column baselines, the cyclic-validation
drivers, sensitivity studies and the reference benchmarks that produce the
thesis results. This code is large, campaign-specific, and evolves with the
research — for example a single 5000+-line reduced-column driver with dozens of
`KOBATHE_*` experiment switches. Treating it as part of the stable public
surface would tie the library's API to the shape of one research campaign.

## Decision

Scope `validation/` explicitly as a **campaign appendix**: it *uses* the core
library but is not part of the public API. Concretely:

- the API reference excludes `validation/` (→ {doc}`0013-curated-api-reference`);
- the core (`analysis/`, `reconstruction/`, …) never depends on `validation/`;
- its many `KOBATHE_*` knobs are documented as validation instruments
  (on a configuration page of the site), not as core configuration.

## Consequences

- **Easier:** the public surface stays small and stable while the campaign code
  changes freely; readers are told plainly which code they can build on;
  a future split into `campaigns/` or `examples/` is prepared.
- **Harder:** the boundary must be enforced (no core → validation includes); the
  campaign drivers, being appendix, get less API polish — intentionally.

## Alternatives considered

- **Promote the reduced-column drivers to first-class API.** Rejected: they
  encode one campaign's decisions and would freeze the API around them.
- **Delete them from the repository.** Rejected: they are the reproducibility
  record for the thesis results and must ship with the code.
