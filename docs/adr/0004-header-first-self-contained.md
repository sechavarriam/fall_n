# ADR 0004 — Header-first, self-contained headers

**Status:** accepted

## Context

The library is template-heavy (→ {doc}`0001-concepts-over-inheritance`), so
most of it must live in headers anyway. The open question is include hygiene:
whether a header may rely on its includers having pulled in its dependencies
first (the old "umbrella header" style), or must stand on its own.

## Decision

Ship a **header-first** library where **every header is self-contained**: it
`#include`s exactly what it uses and compiles in isolation. Consumers link the
CMake target `fall_n::fall_n` (or put `include/` and the directory of the
generated `fall_n/version.hh` on their include path) and include the specific
headers as `<fall_n/...>`, or the umbrella of a namespace, for the surface they
need.

The project-wide umbrella `header_files.hh` was removed in 0.1.0
({doc}`../guides/migrate`). Each namespace has an umbrella header, such as
`<fall_n/mat.hh>`, that declares nothing and includes the public headers of the
namespace, and `<fall_n/fall_n.hh>` includes the root headers and the umbrellas
of the core namespaces. Since every header compiles on its own, an umbrella only
shortens the include list.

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
- **Precompiled-header-only builds.** Kept as an *optimization* of the test
  targets (`tests/support/pch.hh`, off with `CMAKE_DISABLE_PRECOMPILE_HEADERS=ON`)
  layered on top of self-contained headers, not as a substitute for them.
