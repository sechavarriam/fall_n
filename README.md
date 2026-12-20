# fall_n

`fall_n` is a C++23 finite-element research library for nonlinear structural
analysis, with a focus on reinforced-concrete structures and beam-to-continuum
multiscale (FE²) coupling. It is developed as part of a doctoral research
project at the Universidad Nacional de Colombia.

> **Status.** Research code under active development, pre-1.0. The public
> surface is stabilising module by module; expect breaking changes until a
> tagged release. See [Roadmap](#roadmap).
>
> **History.** The public history was rewritten on 11 December 2026, before
> the first release. [docs/history.md](docs/history.md) lists what changed and
> maps the old commit identifiers to the new ones.

## Highlights

- **Elements**: Timoshenko beams with configurable axis quadrature
  (Gauss–Legendre, Gauss–Lobatto, Gauss–Radau), MITC shells, trusses,
  fiber sections, and 3D Lagrangian/serendipity continuum elements
  (hex8/hex20/hex27), with small-strain, total-Lagrangian,
  updated-Lagrangian, and corotational kinematic policies.
- **Constitutive models**: a Ko–Bathe 3D concrete model with octahedral
  invariants, crack-band regularization and cyclic crack closure;
  Menegotto–Pinto steel; Kent–Park concrete; damage and plasticity
  compositions with explicit commit/rollback state chains.
- **Solvers**: PETSc-backed nonlinear statics (SNES), implicit dynamics
  (Newmark), arc-length continuation, Levenberg–Marquardt and regularized
  Newton continuation, and TAO-based energy continuation, with a
  Newton↔LM state machine for hard cyclic problems.
- **Multiscale (FE²)**: one-way downscaling, lagged feedback coupling, and
  iterated two-way FE² between structural beam models and 3D continuum
  submodels, including embedded rebar coupling and XFEM-like local
  enrichment for cracks.
- **Metaheuristics**: a cultural algorithm for tuning solver/continuation
  parameter sets over benchmark campaigns.
- **Compile-time audit layer**: the supported combinations of element
  family × kinematic formulation × analysis route are encoded as concepts
  and `constexpr` catalogs, so unsupported combinations are rejected at
  compile time instead of failing silently at runtime.

### Design principles

- **Concepts over inheritance.** Polymorphism is expressed with C++20/23
  concepts; runtime type-erasure is used only where heterogeneous containers
  genuinely need it. The tree contains no CRTP: static reuse such as
  `Strain<N>` deriving from `VoigtVector<N>` is plain inheritance from a
  base parameterized by the component count.
- **Semantics in the type system.** Kinematic formulation and work-conjugate
  stress/strain pairing are encoded as compile-time metadata rather than
  runtime flags, and each element accepts a formulation through a concept that
  checks the members the element calls.
- **State discipline.** Constitutive and model state advance through explicit
  commit / rollback / checkpoint chains, so a diverged solve never corrupts
  the next step.

## Requirements

- CMake ≥ 3.25 and Ninja (or another generator)
- A C++23 compiler (GCC 14+ is the reference toolchain)
- MPI
- [PETSc](https://petsc.org) (with TAO)
- [Eigen3](https://eigen.tuxfamily.org)
- [VTK](https://vtk.org) (IO/XML and filter modules)
- OpenMP (optional, used when available)

Warnings are treated as errors by default; pass `-DFALL_N_WERROR=OFF` to
`cmake` when building with a third-party compiler that emits its own
diagnostics.

## Build

### Windows (MSYS2 / UCRT64)

Install the toolchain and dependencies from an MSYS2 shell:

```bash
pacman -S mingw-w64-ucrt-x86_64-{gcc,cmake,ninja,eigen3,vtk,petsc,msmpi}
```

Configure and build from PowerShell (or any shell with
`C:\msys64\ucrt64\bin` on `PATH`):

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
cmake -S . -B build -G Ninja
cmake --build build
```

The CI workflow in `.github/workflows/multiscale-stability.yml` documents
the exact dependency set and the runtime-DLL staging needed on Windows
runners.

### Linux

With PETSc discoverable through `pkg-config` (set `PETSC_DIR` /
`PETSC_ARCH` if using a custom build):

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

## Tests

The test suite registers 145 CTest cases labeled by cost:

```bash
ctest --test-dir build -L unit                 # fast feedback (seconds)
ctest --test-dir build -L 'unit|integration'   # adds solver-level tests
ctest --test-dir build                         # full suite
```

The heaviest cases (`sensitivity_study`, FE² frontier probes) benefit from
an otherwise idle machine or an increased `--timeout`.

## Getting started

The library is header-only: link the CMake target `fall_n::fall_n`, which carries
`include/` and the MPI, PETSc, Eigen and VTK dependencies, and include the headers of the
namespaces you use, for example `<fall_n/Model.hh>` and `<fall_n/NonlinearAnalysis.hh>`.

The programs in `examples/` show complete workflows, from small to large. Each one builds
its model in code, checks its result against a reference and writes a CSV file:

- `cube_linear`: uniaxial tension of an elastic Hex8 block against the exact solution.
- `cantilever_beam`: Timoshenko cantilever under a tip load against the closed-form
  deflection.
- `material_point`: Menegotto–Pinto, Kent–Park and Ko–Bathe 3D driven point by point,
  with a seeded steel history.
- `fiber_section`: moment–curvature of a reinforced-concrete fiber section under axial
  load against hand calculations.
- `rc_column_cyclic`: fiber-section column under axial load and cyclic drift.
- `fe2_cantilever`: elastic two-scale cantilever, one-way and two-way, against the
  section stiffnesses and the one-scale deflection.

A top-level build compiles them (`FALL_N_BUILD_EXAMPLES`), and `ctest -L example` runs
them.

## Repository layout

| Directory | Content |
|---|---|
| `include/fall_n/` | the core headers (`Domain`, `Node`, `Material`, `Element`, `Model` and the three analyses) and one directory per namespace |
| `include/fall_n/util`, `petsc`, `optim` | utilities and timers, RAII wrappers over PETSc objects, metaheuristics (cultural algorithm, CMA-ES) |
| `include/fall_n/math`, `gauss`, `geom`, `mesh` | tensors and bases, quadrature rules, reference cells, the PETSc DMPlex mesh and the Gmsh reader |
| `include/fall_n/bc`, `kin`, `mat`, `rc` | loads and constraints, kinematic formulations, constitutive laws, reinforced-concrete sections |
| `include/fall_n/elem`, `xfem` | element formulations (continuum, truss, beam, shell) and the cracked continuum |
| `include/fall_n/solve`, `io`, `fe2` | solution controls and continuation, VTK and CSV output, two-scale analysis |
| `examples/` | complete programs, each checked against a reference |
| `tests/` | CTest suite |
| `perf/` | timing and allocation probes of the element assembly |
| `tools/` | naming, lint, golden-run and metadata tools |
| `doc/figures/validation_reboot/` | evidence files cited by the doctoral thesis |

## Documentation

User and developer documentation lives in `docs/` and builds with Sphinx. It
covers how to use and extend the library. The LaTeX development log that
accompanied the doctoral research is kept in the author's archive.
[docs/history.md](docs/history.md) explains how the public history was
rewritten before the first release.

## Roadmap

- **Scriptable public API.** A stable, language-agnostic C API surface so the
  library can be driven from an interpreter, in the spirit of OpenSees /
  OpenSeesPy. The binding layer is intended to be generic enough to host
  multiple front-ends — a Python package first, and a Julia interface
  (a promising scripting language for numerical work) as a second target —
  over one shared core.
- **User-documentation site.** A modern documentation system with class
  diagrams, rendered equations, and a bibliography, extensible by future
  contributors.
- **Continued module hardening.** Encapsulation of the remaining public raw
  state, and splitting the large validation-campaign translation units into
  reusable library seams.

## License

Copyright (C) 2022–2026 Sebastián Echavarría Montaña.

`fall_n` is distributed under the Mozilla Public License, version 2.0
(MPL-2.0) — see [LICENSE](LICENSE). It is distributed WITHOUT ANY WARRANTY.
The validation evidence under `doc/figures/validation_reboot/` (JSON and CSV
tables) is licensed under CC-BY-4.0 ([LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt)),
and everything else under MPL-2.0. The versions published before this license
change (the `master` branch and the tag `campaigns-2026-09`) remain available
under the GNU General Public License, version 3 or later. PETSc (BSD-2-Clause),
Eigen (MPL-2.0) and VTK (BSD-3-Clause) are used under their own licenses.
