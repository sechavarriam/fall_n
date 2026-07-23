# ADR 0009 — A materials-factory seam decouples the multiscale core from constitutive choices

**Status:** accepted

## Context

The FE² multiscale core drives local 3D submodels whose materials are, today,
reinforced-concrete-specific (Ko–Bathe concrete, Menegotto–Pinto steel). If the
coordinator and the local evolver *named those types directly*, the multiscale
core would be welded to one constitutive family, and — worse — the core
(`reconstruction/`) would depend on the campaign layer (`validation/`), an
inverted dependency.

## Decision

Insert a **factory seam**. The multiscale/reconstruction layer depends on
abstract local-material factories (`materials/SubmodelMaterialFactory.hh`); the
Ko–Bathe/Menegotto reference pair is *one* materials-module realization of that
factory (`materials/SubmodelMaterialFactoryDefaults.hh`), not a hard-wired
choice. Value types shared across the local-model contract (e.g. the VTK
snapshot returned by `write_vtk_snapshot`) live in `reconstruction/`, so the
core never has to reach into `validation/` to name its own return types.

## Consequences

- **Easier:** the seam is the extension point for future local models
  (enriched/XFEM, DG local formulations) without touching the coordinator; the
  dependency direction is correct (`validation` → `reconstruction`, never the
  reverse).
- **Harder:** one more indirection between "the coordinator wants a local
  material" and "here is a concrete Ko–Bathe material"; the factory contract is
  another surface to keep stable.

## Alternatives considered

- **Name the concrete RC materials in the coordinator.** Rejected: it hard-wires
  one constitutive family and inverts the layer dependency.
