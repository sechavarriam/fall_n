# fall_n

fall_n is a C++23 finite-element library for the nonlinear analysis of structures, with a
focus on reinforced concrete. It provides continuum, truss, beam and shell elements, fiber
sections, constitutive laws for concrete and steel, static, dynamic and continuation solvers
on PETSc, VTK output, and two-scale (FE²) analysis that couples a frame model with continuum
models of its critical regions.

:::{admonition} Version 0.3.0
:class: note

The API is unstable: any 0.y release may change it. The {doc}`reference/changelog` lists the
changes, the experimental parts and the known limitations of each release.
:::

The site has four parts.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

Complete programs from `examples/`, from an elastic block to a two-scale
reinforced-concrete column, each checked against a reference.
:::

:::{grid-item-card} Guides
:link: guides/index
:link-type: doc

Installation, use from CMake, results and VTK output, solver options, new materials, elements
and discretizations, citation, and porting from the snapshot names.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc

The API by namespace, notation, units, glossary, file formats, CMake options, the tests, the
reference benchmarks, the name map, the bibliography and the changelog.
:::

:::{grid-item-card} Explanation
:link: explanation/index
:link-type: doc

Architecture, state, verification, the two scales, material theory, elements, solvers,
limitations, versions and the decision records.
:::

::::

```{toctree}
:hidden:
:maxdepth: 2

tutorials/index
guides/index
reference/index
explanation/index
```

```{toctree}
:hidden:
:caption: Project

dev/style
history
```
