# Getting started

This page assumes a working build (see {doc}`installation`).

## Consuming the library

`fall_n` is header-only. CMake exposes an interface target that carries the include
directory and the dependency set:

```cmake
target_link_libraries(my_app PUBLIC fall_n::fall_n)
```

Then include the headers of the namespaces you use, for example the two-scale analysis:

```cpp
#include <fall_n/fe2/Analysis.hh>
```

:::{note}
Umbrella headers pull in a large dependency graph. For a narrow use, include
the specific module headers instead; every header in the library is
self-contained.
:::

## Entry points to read

The programs in `examples/` show complete workflows, from small to large. Each has a
CMake target `fall_n_example_<name>` and a CTest entry `example.<name>`.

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
