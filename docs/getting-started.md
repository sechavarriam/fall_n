# Getting started

This page assumes a working build (see {doc}`installation`).

## Consuming the library

`fall_n` is header-first. Add the repository root to your include path and
link the dependency set. CMake exposes an interface target that bundles
exactly that:

```cmake
target_link_libraries(my_app PUBLIC fall_n::multiscale_api)
```

Then include the umbrella for the surface you need — for example the FE²
coupling layer:

```cpp
#include "src/analysis/MultiscaleAPI.hh"
```

:::{note}
Umbrella headers pull in a large dependency graph. For a narrow use, include
the specific module headers instead; every header in the library is
self-contained.
:::

## Entry points to read

The repository root carries executable drivers that show complete workflows,
from small to large. Each has a matching CMake target.

| Driver | What it shows |
|---|---|
| `main.cpp` | minimal smoke driver |
| `main_seismic.cpp` | linear-dynamic frame under the El Centro record |
| `main_multiscale.cpp` | basic beam ↔ continuum FE² coupling |
| `main_table_cyclic_validation.cpp` | progressive 5-case cyclic validation of the FE² pipeline |
| `main_lshaped_multiscale_16storey.cpp` | 16-storey irregular building, 3-component seismic, FE² columns |

Reading them in that order is the fastest way to see how a model is
assembled, constrained, solved and exported.

## The shape of an analysis

Every driver follows the same five steps:

1. **Build a domain** — read a Gmsh mesh, or use one of the programmatic
   builders (`PrismaticDomainBuilder`, `BuildingDomainBuilder`).
2. **Choose element and material** — an element formulation plus a kinematic
   policy, and a constitutive law with its update strategy.
3. **Assemble a model** — `Model<...>` binds elements, DOFs and PETSc
   vectors/matrices.
4. **Run an analysis** — `fall_n::LinearAnalysis`, `fall_n::NonlinearAnalysis`
   (PETSc SNES), `fall_n::DynamicAnalysis` (Newmark), or a continuation
   solver.
5. **Export** — VTK/VTM writers under `src/post-processing/`.

The incremental drivers additionally take a *control* object
(`fall_n::LoadControl`, `fall_n::DisplacementControl`,
`fall_n::ArcLengthControl`, or `fall_n::make_control(...)` for a lambda) that
prescribes how the external state advances with the load parameter.

```{todo}
Add a complete, compilable minimal example here (build a small cantilever,
solve it, write a VTU) once the scriptable public API lands — see the Roadmap
in the project README.
```

## Environment configuration

Several validation drivers and the Ko–Bathe concrete path read `KOBATHE_*`
environment variables that select solver policies and physical variants.
Unset variables always fall back to documented defaults. See
{doc}`configuration`.
