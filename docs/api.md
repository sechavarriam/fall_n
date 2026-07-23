# API reference

These pages are extracted from the source by Doxygen and rendered by Breathe,
so the code is the single source of truth. Regenerate with:

```bash
doxygen docs/Doxyfile
sphinx-build -b html docs docs/_build/html
```

:::{note}
The reference is **curated per module** with targeted directives rather than a
flat `doxygenindex`/`doxygenfile` dump. Sphinx's C++ domain asserts when it
tries to cross-reference the bulk of this codebase's heavily-templated
declarations (policy templates, `requires`-clauses), so symbols are added
deliberately and each is verified to render. This also gives a better-organised
reference than a flat symbol dump. `src/validation/` is excluded (it is a
thesis-campaign appendix, not public API).
:::

## Analysis drivers

```{eval-rst}
.. doxygenclass:: fall_n::LinearAnalysis
   :project: fall_n
   :members:

.. doxygenclass:: fall_n::NonlinearAnalysis
   :project: fall_n
   :members:

.. doxygenclass:: fall_n::DynamicAnalysis
   :project: fall_n
   :members:
```

## Continuation solvers

```{eval-rst}
.. doxygenclass:: fall_n::ArcLengthSolver
   :project: fall_n
   :members:

.. doxygenclass:: fall_n::RegularizedNewtonContinuation
   :project: fall_n
   :members:
```

## Incremental control

```{eval-rst}
.. doxygenstruct:: fall_n::LoadControl
   :project: fall_n
   :members:

.. doxygenstruct:: fall_n::DisplacementControl
   :project: fall_n
   :members:

.. doxygenstruct:: fall_n::ArcLengthControl
   :project: fall_n
   :members:
```

## Multiscale (FE²)

```{eval-rst}
.. doxygenclass:: fall_n::MultiscaleAnalysis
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

## Concepts

The library expresses its contracts as C++20/23 concepts — this is the primary
extension mechanism (see {doc}`contributing`). The concepts a developer is most
likely to model when adding a component:

**Constitutive laws**

```{eval-rst}
.. doxygenconcept:: ConstitutiveRelation
   :project: fall_n

.. doxygenconcept:: ConstitutiveIntegratorConcept
   :project: fall_n

.. doxygenconcept:: ConjugatePair
   :project: fall_n
```

**Elements and integration**

```{eval-rst}
.. doxygenconcept:: FiniteElement
   :project: fall_n

.. doxygenconcept:: QuadratureStrategy
   :project: fall_n
```

**Analysis and multiscale**

```{eval-rst}
.. doxygenconcept:: fall_n::IncrementalControlPolicy
   :project: fall_n

.. doxygenconcept:: fall_n::LocalModelAdapter
   :project: fall_n
```

:::{note}
`doxygenconcept` renders C++20 concepts correctly here; the earlier C++-domain
crash was specific to the bulk `doxygenindex`/`doxygenfile` directives, not to
concepts. Concepts are therefore documented like any other symbol — one
targeted directive each.
:::
