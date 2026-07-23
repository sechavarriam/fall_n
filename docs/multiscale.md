# Multiscale (FE²)

The multiscale layer couples a structural (beam) macro model to 3D continuum
subscale models, one per promoted macro site. It is the most mature
publication-path subsystem of the library.

## The coupling picture

At selected macro integration points ("coupling sites"), the beam section
response is not evaluated from a closed-form section law but **homogenized
from a local 3D continuum solve**. The macro solver provides the section
kinematics; the local model returns the section force resultants and a
condensed section tangent; the two are iterated to a fixed point.

```{mermaid}
graph LR
    macro["Macro beam model<br/>(NonlinearAnalysis)"] -- section strain --> bridge[BeamMacroBridge]
    bridge -- imposed kinematics --> local["Local 3D submodel<br/>(continuum / XFEM)"]
    local -- forces + tangent --> homog[Homogenizer]
    homog -- section response --> bridge
    bridge -- injected response --> macro
```

## The driver

`MultiscaleAnalysis` owns the staggered coupling protocol. Its collaborators
are injected at compile time through concepts:

- `MacroSolverT` — a checkpointable steppable solver (e.g. `NonlinearAnalysis`)
- `MacroBridgeT` — extracts macro kinematics / injects section response
- `LocalModelT` — a `LocalModelAdapter` (a section-specialised subscale model)
- `ExecutorT` — serial or parallel dispatch over the coupling sites

Each step advances the macro solver, drives one local model per site through
the executor, homogenizes each response, and iterates the two-way fixed point
with a relaxation policy and a convergence check. Rollback and restart flow
through `RestartBundle` (macro + local checkpoints and the last converged
responses).

## Coupling modes

- **One-way downscaling** — the macro state drives the local models, but the
  homogenized response is not fed back into the macro solve. Useful for
  post-hoc local analysis of a converged macro run.
- **Lagged feedback** — the previous step's homogenized response is injected
  into the current macro solve.
- **Iterated two-way FE²** — macro and local are iterated to a fixed point
  within the step; this is the full FE² coupling.

## Work-conjugate section carriers

The macro↔local exchange uses two carriers with one fixed `Vector6` component
ordering. Their power pairing is $P = \text{forces}^{\!\top}\!\cdot
\dot{\text{strain}}$:

- `MacroSectionState` — the section generalized `strain` and its conjugate
  `forces`.
- `SectionHomogenizedResponse` — `forces`, a $6\times6$ `tangent` =
  $\mathrm{d}(\text{forces})/\mathrm{d}(\text{strain})$, and a `strain_ref`.

Together `(strain_ref, forces, tangent)` define the affine section law

$$
s(e) = \text{forces} + \text{tangent}\cdot(e - \text{strain\_ref}),
$$

which is the object that relaxation and macro-failure backtracking operate on
(not raw force/tangent arrays). The homogenized tangent can be validated
against an adaptive finite-difference reference with configurable
physically-weighted norms.

## Relaxation

Two-way fixed-point iteration in heavily-cracked states develops a period-2
"sawtooth" that a constant relaxation cannot kill. `AitkenRelaxation`
(`CouplingStrategy.hh`) adapts the relaxation factor $\omega$ from successive
staggered increments {cite}`KuttlerWall2008`:

$$
\omega_{k+1} = -\,\omega_k\,
\frac{\Delta r_k \cdot (\Delta r_{k+1} - \Delta r_k)}{\lVert \Delta r_{k+1} - \Delta r_k \rVert^2}.
$$

:::{note}
`AitkenRelaxation` holds a single scalar/vector state, so it is correct for
**one** coupling site. With multiple sites the states would mix — use one
instance per site before scaling to buildings.
:::

## Local enrichment (XFEM)

When a local continuum site localizes, it can be promoted to an XFEM-enriched
subscale model (`src/xfem/`): a shifted-Heaviside enrichment carries the
displacement discontinuity, and a cohesive traction–separation law
(`CohesiveCrackLaw`) governs the crack. Embedded reinforcement is coupled to
the host through a penalty law. Activation is guarded by
`EnrichmentActivationPolicy`, which promotes a site only once a damage /
principal-strain threshold and a macro-load-step gate are met.

Interface kinematics (`CrackKinematics`) use a mode-mixity weight $\beta$ in

$$
\delta_{\text{eff}} = \sqrt{\langle\delta_n\rangle^2 + \beta^2\,\lVert\delta_t\rVert^2},
$$

with a Macaulay bracket on the normal opening (compression contributes no
effective separation).

:::{warning}
The cohesive stack works in metres; `CrackKinematics::crack_band_opening_mm`
is the one helper in millimetres. A metre/mm confusion is a 1000× error.
:::

## Public surface

The explicit public multiscale umbrella is `src/analysis/MultiscaleAPI.hh`
(CMake target `fall_n::multiscale_api`). The local continuum-material factory
boundary that supports it lives in
`src/materials/SubmodelMaterialFactory.hh`; the Ko–Bathe/Menegotto reference
defaults are one materials-module realization, and the seam is intended for
future local-model variants (enriched/XFEM, DG local formulations).
