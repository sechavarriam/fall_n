# The test suite

`fall_n` ships a CTest suite of ~145 cases, labeled by cost (`unit`,
`integration`, `slow`) so a contributor can get fast feedback and CI can gate on
the full set:

```bash
ctest --test-dir build -L unit                 # seconds
ctest --test-dir build -L 'unit|integration'   # adds solver-level tests
ctest --test-dir build                         # everything
```

This section documents the tests **by theme**. Each test is described along
three axes:

- **Implementation** — what it constructs and the assertions it makes.
- **Motivation** — the property it protects, or the regression/bug it guards.
- **Theory** — the underlying physics or numerics it exercises.

The intent is that a test is not an opaque pass/fail but a *readable statement of
a property the library must keep*: which theorem, conjugate pair, or numerical
identity it pins down, and why breaking it would be wrong.

## Core and unit tests

```{toctree}
:maxdepth: 1

continuum-tensors
elements-geometry
elements-structural
materials-concrete
materials-infra
numerics
analysis-solvers
analysis-continuation
bordered-arclength
domain-mesh
multiscale-core
multiscale-fe2
multiscale-smokes
seismic
xfem
catalogs
postprocessing
infrastructure
```

## Validation-campaign tests (appendix)

These exercise the `src/validation/` reproducibility appendix — the reduced
RC-column benchmarks, their audit catalogs, and the sensitivity studies behind
the thesis results. They are mostly `integration`/`slow`, not classic unit
tests (see {doc}`../adr/0010-validation-is-appendix`).

```{toctree}
:maxdepth: 1

validation-drivers
reduced-rc-baselines
reduced-rc-catalogs
reduced-rc-studies
```
