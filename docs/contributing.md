# Contributing

For step-by-step instructions on *adding* a component (a material, an element,
a quadrature, a loading protocol, an FE² local model), see the
{doc}`how-to guides <guides/index>`. This page covers the conventions that apply
to any change.

## Style and architecture

The library has a small number of binding conventions. Follow them; they are
what keeps the abstraction cost at zero.

**Concepts over inheritance.** Express a contract as a C++20/23 concept.
Reach for runtime type-erasure only where a heterogeneous container genuinely
requires it. Do not introduce CRTP: the tree contains none, and static reuse
such as `Strain<N>` deriving from `VoigtVector<N>` is plain inheritance from
a base parameterized by the component count.

**Put semantics in the type.** If a property is known at compile time —
kinematic formulation, work-conjugate pairing, whether a solver route is
validated — encode it as compile-time metadata (a trait, a concept, a
`constexpr` catalog entry), not a runtime flag or a comment.

**Keep headers self-contained.** Every header must compile on its own. Verify
with:

```bash
echo '#include "src/path/Header.hh"' > /tmp/probe.cpp
c++ -std=gnu++23 -fsyntax-only -I. <flags> /tmp/probe.cpp
```

**Banner every module header.** A `// ===` banner stating what the file
provides and — for physics — the model semantics: driving forces, history
variables, work-conjugate pairs, and the units of any calibrated constant.
Physical statements in banners must match the code; an inaccurate banner is
worse than none.

**Respect the state discipline.** Never write trial state into committed
history. New constitutive laws must implement the commit / rollback /
checkpoint chain so a diverged solve can be retried cleanly.

## Tests

Every behavioural change needs a test. The suite is labelled by cost
(`unit`, `integration`, `slow`); register new cases with the
`fall_n_add_test` helper in `CMakeLists.txt`.

```bash
ctest --test-dir build -L unit                 # while developing
ctest --test-dir build                         # before proposing a change
```

The full suite must be green before a change is proposed. Warnings are errors
(`-Werror`) by default.

## Documentation

- **This site** (`docs/`) documents how to *use and extend* the library.
- **`doc/`** (LaTeX) is the development log / research bitácora — the record
  of how the code came to be. It is not a manual and should not be edited to
  document usage.
- **`CHANGELOG.md`** carries the near-commit history of milestones.

When you add a public abstraction, document it here and give it a banner in
the header; when you add a citation, add the entry to `docs/references.bib`.

## Commit messages

Spanish, with an area prefix that matches the module touched:

```
materials: <qué cambió y por qué>
analysis:  ...
tests:     ...
build:     ...
docs:      ...
```

Explain the *reason* and, for anything touching physics or numerics, the
semantics that are preserved or changed. State what was verified (build,
which tests).
