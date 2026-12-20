# ADR 0012 — Warnings are errors by default, with an escape hatch

**Status:** superseded by {doc}`0015-conventions-of-v0-1-0`

## Context

A heavily-templated C++23 codebase generates warnings that are frequently real
defects (unused results, sign mismatches, uninitialized members). Left as
warnings, they scroll past and accumulate. But the library must also build on
third-party toolchains whose warning sets differ and would otherwise fail a
clean checkout.

## Decision

Treat **warnings as errors by default** (`-Werror` / `/WX`, plus
`-Wall -Wextra -Wpedantic`), gated behind a CMake option:

```cmake
option(FALL_N_WERROR "Treat compiler warnings as errors" ON)
```

The development toolchain (GCC on UCRT64) builds clean under this setting.
Someone building with a different compiler that emits its own diagnostics can
pass `-DFALL_N_WERROR=OFF` without patching the build.

## Consequences

- **Easier:** the tree stays warning-clean on the reference toolchain; a
  regression is caught at the commit that introduces it; contributors cannot
  ignore a warning.
- **Harder:** a new compiler version with new warnings can break the build until
  addressed (which is the point); some third-party or generated code needs the
  escape hatch.

## Alternatives considered

- **Warnings on, not errors.** Rejected: they are ignored and pile up.
- **`-Werror` hard-wired, no option.** Rejected: it makes the library
  un-buildable on any toolchain with a stricter or different warning set, for no
  benefit to those users.
