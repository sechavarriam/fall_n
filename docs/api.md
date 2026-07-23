# API reference

These pages are extracted from the source by Doxygen and rendered by Breathe,
so the code is the single source of truth. Regenerate with:

```bash
doxygen docs/Doxyfile
sphinx-build -b html docs docs/_build/html
```

:::{note}
`src/validation/` is excluded from the API reference: it is a campaign
appendix (thesis drivers and baselines), not part of the public library
surface.
:::

## Analysis

```{eval-rst}
.. doxygenclass:: fall_n::NonlinearAnalysis
   :project: fall_n
   :members:
   :undoc-members:
```

```{eval-rst}
.. doxygenclass:: fall_n::DynamicAnalysis
   :project: fall_n
   :members:
```

```{eval-rst}
.. doxygenclass:: fall_n::MultiscaleAnalysis
   :project: fall_n
   :members:
```

## Incremental control

```{eval-rst}
.. doxygenstruct:: fall_n::LoadControl
   :project: fall_n
   :members:
```

```{eval-rst}
.. doxygenstruct:: fall_n::DisplacementControl
   :project: fall_n
   :members:
```

```{eval-rst}
.. doxygenstruct:: fall_n::ArcLengthControl
   :project: fall_n
   :members:
```

## Continuum

```{eval-rst}
.. doxygenclass:: continuum::SymmetricTensor2
   :project: fall_n
   :members:
```

## PETSc handles

```{eval-rst}
.. doxygenclass:: petsc::OwnedHandle
   :project: fall_n
   :members:
```

```{todo}
Curate this page into per-module sections (elements, materials, solvers,
multiscale) with prose introductions.

A flat `doxygenindex` dump is deliberately *not* used: Sphinx's C++ domain
currently asserts when resolving cross-references over this codebase's
heavily-templated declarations (concepts, policy templates). Symbols are
therefore added deliberately, one at a time, and verified to render.
```
