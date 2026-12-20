<!-- SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña -->
<!-- SPDX-License-Identifier: MPL-2.0 -->

# ADR 0015 — Conventions of v0.1.0

**Status:** accepted; supersedes {doc}`0010-validation-is-appendix`,
{doc}`0011-three-written-records`, {doc}`0012-warnings-as-errors` and
{doc}`0013-curated-api-reference`; amends {doc}`0001-concepts-over-inheritance`

## Context

Version 0.1.0 is the first release of fall_n and the first version that others build on.
Before it, the code grew with the research that used it: names of three generations lived
side by side, many longer than 30 characters, type chains ran past a line, comments mixed
explanation with the history of the work, and the research drivers shared the tree with the
library. Four records no longer describe the repository:

- 0010 treats a `validation/` tree of research drivers as an appendix of the library. That
  tree is no longer in the tip of the repository.
- 0011 keeps three written records, two of which left the repository before the release.
- 0012 turns warnings into errors by default, which fails the build of a user whose
  compiler warns differently.
- 0013 curates the API reference by hand, so public entities can stay undocumented.

0001 also states that the tree contains no CRTP. The release keeps concepts for contracts,
but strong types gain reusable operations best through mixins that inject them, which is
CRTP.

## Decision

1. **Naming.** Every name follows the norm in {doc}`../dev/style`: a closed list of
   namespaces with layers, rules N1 to N33, a closed vocabulary, a notation table for the
   locals of numerical kernels, and one schema for the strings written to files.
   `tools/naming/check.py` checks what it can, and each exception carries its reason in
   `tools/naming/exceptions.toml`. 0.1.0 has no compatibility aliases for the names of the
   research snapshot: a program written against the snapshot is ported, not kept compiling.
2. **Comments.** Comments follow the comment norm of the same page: Doxygen `///` comments in
   a fixed order, the deviation rule, and no history, dates, campaign or phase names, or code
   commented out. `tools/lint/comments.py` checks it.
3. **Static mixins (amends 0001).** CRTP is allowed for one purpose: a static mixin class
   that injects operations into a strong type, which carries the data and the identity while
   the mixin supplies the operations. Contracts, static dispatch and interfaces stay
   concepts, as 0001 decides.
4. **Research code (supersedes 0010).** The research drivers, studies and scripts are not
   part of the release tree. They remain readable in the history, in the frozen branch
   `master` and in the tag `campaigns-2026-09`, whose executables reproduce the published
   results. The programs that ship are the examples, each checked against a reference, and
   the tests.
5. **Written records (supersedes 0011).** The repository keeps the documentation site under
   `docs/`, the decision records in `docs/adr/` and `CHANGELOG.md`, a new changelog in the
   Keep a Changelog format that starts at 0.1.0. A change that moves output gets an entry
   under "Changed (output)" or "Fixed", marked when it changes results.
6. **Warnings (supersedes 0012).** `FALL_N_WERROR` is off by default. The development
   presets (`dev`, `debug`) and the Windows lane of the continuous integration turn it on, so
   the reference toolchain stays free of warnings and a user's compiler does not break the
   build.
7. **API reference (supersedes 0013).** Every public entity under `include/` is documented.
   Doxygen runs over `include/` with `WARN_IF_UNDOCUMENTED` and warnings as errors, leaving
   out `detail`, so an undocumented entity fails the build of the documentation. The site
   presents the namespaces on curated pages and links the complete Doxygen index.

## Consequences

- **Easier:** names, comments and layers are checked on every change instead of argued
  about; a reader finds one word for one concept; the documentation build reports what is
  undocumented; the library builds with compilers whose warnings differ.
- **Harder:** every program written against the snapshot has to be ported by hand; the norm
  has parts that no tool checks (N4, N8, N10, N18, N20, N23, N28, N30, N32 and the order of a
  comment), which review has to carry; a new warning fails only the builds that use those
  presets.

## Alternatives considered

- **Compatibility aliases for the snapshot names.** Rejected: thousands of aliases would
  double the public surface of a release whose interface is unstable anyway, and the tag
  already preserves the old names.
- **Keep the drivers as an appendix.** Rejected: their options and environment variables
  would become part of what the release supports.
- **No CRTP at all.** Rejected for mixins: without them every strong type repeats its
  operations or derives them from a base that cannot return the derived type.
