# ADR 0013 — A curated Breathe API reference, not a flat symbol dump

**Status:** superseded by {doc}`0015-conventions-of-v0-1-0`

## Context

The documentation site (Sphinx + MyST + Breathe over Doxygen XML) needs an API
reference. The obvious approach — a flat `doxygenindex` / `doxygenfile` dump of
everything Doxygen extracts — crashes Sphinx's C++ domain on this codebase:
`_resolve_xref_inner` asserts (`assert parent_symbol`) when it tries to
cross-reference the bulk of the heavily-templated declarations (policy
templates, `requires`-clauses). The crash was reproduced and isolated to the
*bulk* directives; targeted directives, including `doxygenconcept`, render
fine.

## Decision

Build the API reference from **targeted, per-module directives**
(`doxygenclass`, `doxygenstruct`, `doxygenfunction`, `doxygenconcept`) —
adding public symbols deliberately and grouping them by module — rather than a
flat dump. C++20 concepts are documented like any other symbol, one
`doxygenconcept` each. The reason is stated on the API page so a future editor
does not reintroduce the crashing bulk directives.

## Consequences

- **Easier:** the reference builds robustly on current Sphinx/Breathe; it reads
  as an organized, module-oriented reference rather than an alphabetical symbol
  wall; concepts (a defining feature of this codebase) are first-class.
- **Harder:** new public symbols must be added to the reference by hand — the
  reference is curated, not exhaustive; coverage is a maintenance task, not
  automatic.

## Alternatives considered

- **Flat `doxygenindex`.** Rejected: it crashes the C++ domain here and, even
  when it works, produces a poor reading experience.
- **Pin an older Sphinx to dodge the assertion.** Rejected: curation fixes the
  root problem (bulk cross-referencing of un-parseable templates) and yields a
  better reference regardless of toolchain version.
- **Doxygen's own HTML (m.css) instead of Breathe.** A real alternative
  (see the documentation-strategy note); deferred in favour of one Sphinx site
  that unifies narrative, API and bibliography.
