# How-to guides

Task-oriented guides for **extending** `fall_n`. Each extension point is a
concept or a type-erased seam; adding a component means modeling the concept or
writing a value type that plugs into the seam — never editing a driver or a base
class.

Before extending anything, read the pattern that underlies every runtime seam:
{doc}`external-polymorphism`.

## Extension points at a glance

| I want to add… | Model this / write this | Guide |
|---|---|---|
| a **constitutive law** | the `ConstitutiveRelation` concept (+ an integrator) | {doc}`adding-a-material` |
| a **quadrature rule** | the `QuadratureStrategy` concept | {doc}`adding-an-element` |
| a **cell geometry** | a value type for `ElementGeometry<dim>` (non-intrusive) | {doc}`adding-an-element` |
| an **element formulation** | the `FiniteElement` concept | {doc}`adding-an-element` |
| a **loading protocol** | the `IncrementalControlPolicy` concept / `make_control` | {doc}`extending-analysis` |
| a **solver strategy** | a `NonlinearSolveProfile` | {doc}`extending-analysis` |
| a **run observer** | an `AnalysisObserver` callback | {doc}`extending-analysis` |
| an **FE² local model** | the `LocalModelAdapter` concept (5 capabilities) | {doc}`extending-analysis` |

## The two rules that make extension cheap

1. **Non-intrusive by default.** A concrete type (a cell, a material relation,
   a quadrature) inherits nothing. It exposes plain members; the library adapts
   it externally (→ {doc}`external-polymorphism`). You can drop in a type you do
   not control.

2. **State discipline is mandatory for stateful components.** Anything that
   carries history (a material, an element, a local model) must implement the
   commit / rollback / checkpoint chain, or it will corrupt a run the first time
   a solver step is rejected (→ {doc}`../adr/0003-state-discipline`).

```{toctree}
:maxdepth: 1

external-polymorphism
adding-a-material
adding-an-element
extending-analysis
```
