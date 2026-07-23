# Post-processing

Results are exported to VTK/VTM through the writers in
`src/post-processing/VTK/`. `VTKModelExporter` is the solver-independent,
material-aware exporter; `StructuralVTMExporter` handles the structural
(beam/shell) block layout; `PVDWriter` assembles time series.

## Stress invariants

The stress measures (`src/continuum/StressMeasures.hh`) follow the standard
3D definitions. Note the conventions, which matter when reading 2D results:

- **von Mises**: $\sigma_{vm} = \sqrt{\tfrac32}\,\lVert \mathbf{s} \rVert$
  where $\mathbf{s}$ is the deviator of the *given* tensor. For a 2D tensor
  this is the plane deviator — it does **not** add a $\sigma_{33}$ term, so it
  is not the plane-stress equivalent stress.
- **Hydrostatic**: $p = \operatorname{tr}(\boldsymbol\sigma)/\text{dim}$ —
  divided by the spatial dimension, not always by 3.
- **Triaxiality**: $\eta = p/\sigma_{vm}$, clamped to $0$ when
  $\sigma_{vm} < 10^{-30}$ to avoid division by zero.

## Gauss-point vs nodal fields

Two families of fields are exported:

- **`qp_*`** — raw values at the Gauss points, **unsmoothed**.
- **nodal fields** — the Gauss-point tensor field projected/smoothed onto the
  nodes.

The projection strategy is `MaterialFieldProjection`:

| Strategy | Method |
|---|---|
| `LumpedL2` | lumped $L^2$ projection |
| `PolynomialPatchRecovery` | superconvergent patch recovery |
| `VolumeWeightedAveraging` | volume-weighted nodal averaging |
| `Auto` | picks one of the above per element / quadrature |

:::{note}
For a **nonlinear** invariant (von Mises, triaxiality), smoothing the tensor
field and then taking the invariant is not the same as taking the invariant
per Gauss point and then smoothing. The nodal invariant fields are computed
from the projected tensor, so compare them to `qp_*` (unsmoothed) with that in
mind.
:::

## Time series

`PVDWriter` writes a `.pvd` index over per-step `.vtu`/`.vtm` files so a
transient run opens as a single animated dataset in ParaView.
