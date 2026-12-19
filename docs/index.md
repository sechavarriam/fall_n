# fall_n

`fall_n` is a C++23 finite-element research library for nonlinear structural
analysis, focused on reinforced-concrete structures and beam-to-continuum
multiscale (FE²) coupling. It is developed as part of a doctoral research
project at the Universidad Nacional de Colombia.

:::{admonition} Status
:class: warning

Research code under active development, pre-1.0. The public surface is
stabilising module by module; expect breaking changes until a tagged release.
:::

## What this site is

This is the **user and developer documentation**: how to build the library,
how to assemble a model, how the abstractions fit together, and how to extend
them. The LaTeX development log that accompanied the doctoral research is not
part of this site and is kept in the author's archive. {doc}`history` explains
how the public history was rewritten before the first release.

## Where to start

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} Installation
:link: installation
:link-type: doc

Dependencies and per-platform build instructions (MSYS2/UCRT64, Linux).
:::

:::{grid-item-card} Getting started
:link: getting-started
:link-type: doc

Your first model and first analysis, from a working build.
:::

:::{grid-item-card} Concepts
:link: concepts
:link-type: doc

The architecture: concepts over inheritance, formulation × element family,
and the commit/rollback state discipline.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc

Declarations extracted from the source by Doxygen.
:::

::::

```{toctree}
:maxdepth: 2
:caption: Using fall_n

installation
getting-started
tutorials/index
concepts
architecture
configuration
```

```{toctree}
:maxdepth: 2
:caption: Modules

elements
materials
solvers
multiscale
mesh
postprocessing
```

```{toctree}
:maxdepth: 2
:caption: Extending fall_n

guides/index
```

```{toctree}
:maxdepth: 2
:caption: Testing

testing/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
bibliography
contributing
history
```
