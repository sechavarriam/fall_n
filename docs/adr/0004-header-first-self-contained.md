# ADR 0004 — Header-first, self-contained headers

**Status:** accepted

## Context

The library is template-heavy (→ {doc}`0001-concepts-over-inheritance`), so
most of it must live in headers anyway. The open question is include hygiene:
whether a header may rely on its includers having pulled in its dependencies
first (the old "umbrella header" style), or must stand on its own.

## Decision

Ship a **header-first** library where **every header is self-contained**: it
`#include`s exactly what it uses and compiles in isolation. Consumers add the
repository root to their include path and include the specific module headers,
or a narrow module umbrella, for the surface they need.

The legacy project-wide umbrella (`header_files.hh`) is retained only for
backward compatibility and is being retired; new code includes directly.

## Consequences

- **Easier:** a consumer can include one header without guessing an ordering;
  the include graph is honest and greppable; IDEs and static analysis work per
  file.
- **Harder:** self-containment must be maintained (verified by compiling a
  one-line `#include "…"` probe under the project flags); some headers carry a
  larger include set than a minimal umbrella would.

## Alternatives considered

- **One big umbrella header.** Rejected: it hides real dependencies, order
  dependence creeps in, and touching any leaf recompiles the world.
- **Precompiled-header-only builds.** Kept as an *optimization*
  (`FALL_N_ENABLE_COMMON_PCH`) layered on top of self-contained headers, not as
  a substitute for them.
