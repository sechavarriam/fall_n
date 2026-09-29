# Concepts and architecture

This page explains the ideas the code is organised around. It is the page to
read before extending the library. It describes *how* the pieces fit; for the
deliberate *decisions* behind them and their trade-offs, see {doc}`architecture`
and the {doc}`Architecture Decision Records <adr/index>`.

## Design principles

**Concepts over inheritance.** Polymorphism is expressed with C++20/23
concepts. Runtime type-erasure is used only where heterogeneous containers
genuinely need it (for example a mesh holding elements of different
formulations). The tree contains no CRTP. Where a strong type reuses
storage and operations, as `Strain<N>` and `Stress<N>` do from
`VoigtVector<N>`, the base is parameterized by the component count and
not by the derived type.

**Semantics in the type system.** Kinematic formulation, the work-conjugate
stress/strain pairing, and analysis-route maturity are compile-time metadata,
not runtime flags. An unsupported combination is a compile error rather than a
silent runtime fallback.

**State discipline.** Constitutive and model state advance through explicit
commit / rollback / checkpoint chains, so a diverged solve never corrupts the
next step.

## Module map

```{mermaid}
graph TD
    domain["domain / mesh<br/>DMPlex domain, Gmsh import"]
    elements["elements<br/>beam, shell, truss, continuum"]
    continuum["continuum<br/>kinematic policies, strain/stress carriers"]
    materials["materials<br/>constitutive models, update strategies"]
    numerics["numerics<br/>quadrature, tensors"]
    analysis["analysis<br/>linear / nonlinear / dynamic, multiscale API"]
    reconstruction["reconstruction<br/>subscale evolution, field transfer"]
    xfem["xfem<br/>enrichment, cohesive laws"]
    petsc["petsc<br/>RAII handles"]
    post["post-processing<br/>VTK export"]

    domain --> elements
    numerics --> elements
    continuum --> elements
    materials --> elements
    elements --> analysis
    petsc --> analysis
    analysis --> reconstruction
    xfem --> reconstruction
    reconstruction --> analysis
    analysis --> post
```

## Work-conjugate pairs

Every formulation commits to a strain measure and its work-conjugate stress
measure. The pairing is recorded as compile-time metadata so the assembly and
the constitutive law cannot disagree:

| Formulation | Strain measure | Conjugate stress |
|---|---|---|
| Small strain | infinitesimal $\boldsymbol{\varepsilon}$ | Cauchy $\boldsymbol{\sigma}$ |
| Total Lagrangian | Green–Lagrange $\mathbf{E}$ | 2nd Piola–Kirchhoff $\mathbf{S}$ |
| Updated Lagrangian | Almansi $\mathbf{e}$ | Cauchy $\boldsymbol{\sigma}$ |
| Corotational | small strain in the corotated frame | Cauchy in the corotated frame |

The internal virtual work is the pairing that assembly integrates,

$$
\delta W_{\text{int}} = \int_{\Omega_0} \mathbf{S} : \delta \mathbf{E} \, \mathrm{d}\Omega_0 ,
$$

for the total-Lagrangian case, with the analogous statement per formulation.

## Formulation × analysis route

Not every element family supports every formulation, and not every
formulation has a validated solver route. The library encodes this as
`constexpr` catalogs (`src/analysis/AnalysisRouteCatalog.hh` and companions)
so that a model/solver combination which is merely *admissible* is
distinguished from one that is *reference-grade*.

The audit layers answer, in order:

1. What does a formulation mean mathematically? (`continuum/`)
2. Is it available for this element family? (`FormulationScopeAudit.hh`)
3. Is there a validated solver route for it? (`AnalysisRouteAudit.hh`)
4. Is a concrete `Model + Solver` slice instantiated and audited?
   (`ComputationalModelSliceAudit.hh`)

:::{note}
These catalogs are metadata for the thesis validation campaign as much as for
the code. Treat them as the normative statement of what the library currently
claims to support.
:::

## Quadrature contract

All quadrature strategies integrate over the **reference** cell,

$$
\int_{\hat{\Omega}} f(\boldsymbol{\xi}) \, \mathrm{d}\hat{\Omega}
\;\approx\; \sum_i w_i \, f(\boldsymbol{\xi}_i) ,
$$

and deliberately do **not** multiply by the element Jacobian $|J|$ — the
element supplies its own differential measure. The weights therefore sum to
the reference-cell measure (2 per axis on $[-1,1]$ for the Gauss families,
$1/D!$ for the $D$-simplex). See `numerics/numerical_integration/QuadratureStrategy.hh`.

## State discipline

```{mermaid}
sequenceDiagram
    participant S as Solver
    participant M as Model
    participant C as Constitutive law
    S->>M: capture_checkpoint()
    S->>C: trial update (strain increment)
    C-->>S: stress, tangent
    alt converged
        S->>C: commit()
        S->>M: advance step
    else diverged
        S->>M: restore_checkpoint()
        S->>S: bisect / regularize / retry
    end
```

Trial state is never written into committed history. This is what allows the
nonlinear drivers to bisect a step, switch Newton↔Levenberg–Marquardt, or run
arc-length continuation without corrupting the material history.

## Where to look next

- Element families and kinematic policies: {doc}`elements`
- Constitutive models and their state chains: {doc}`materials`
- Solver families and continuation: {doc}`solvers`
- FE² coupling: {doc}`multiscale`
- Kinematic policies and strain/stress carriers: `src/continuum/`

```{todo}
Add a mesh-import page (Gmsh preconditions) and a post-processing page (nodal
vs Gauss-point invariant fields, projection strategies) — see the maintainer
audit catalog in AUDITORIA_EJECUCION.md, Bucket C.
```
