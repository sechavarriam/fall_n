# Tutorials

Hands-on, progressive tutorials. Each one builds a complete, runnable program
and is **derived from a compiled, passing test in the suite** — the ground
truth is cited at the top of every tutorial, so you can always read the
in-tree test alongside.

The series is designed around the library's modularity: what you learn in one
tutorial (a quadrature, a material, a control scheme) slots unchanged into the
models of the others.

| Tutorial | You will build | Key seams exercised |
|---|---|---|
| {doc}`tutorial-first-structure` | a 3D hex cantilever from scratch, no mesh file | `Domain` · `ElementGeometry` · `Model` · `LinearAnalysis` |
| {doc}`tutorial-materials` | elastic and nonlinear materials, assigned per element | `ConstitutiveRelation` · integrator · `Material<Policy>` |
| {doc}`tutorial-fiber-sections` | a reinforced-concrete fiber section in a beam | `FiberSection` · `RCSectionBuilder` · `TimoshenkoBeamN` |
| {doc}`tutorial-modularity` | one model, four independent axes of variation | quadrature · kinematic policy · solver profile · control |

Before starting, make sure the library builds on your machine
({doc}`../installation`) and skim {doc}`../concepts` for the vocabulary.

```{toctree}
:maxdepth: 1
:hidden:

tutorial-first-structure
tutorial-materials
tutorial-fiber-sections
tutorial-modularity
```
