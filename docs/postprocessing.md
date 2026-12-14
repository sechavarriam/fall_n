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

| Strategy | Label | Method |
|---|---|---|
| `LumpedL2` | `lumped_l2` | lumped $L^2$ projection |
| `PolynomialPatchRecovery` | `patch_recovery` | superconvergent patch recovery |
| `VolumeWeightedAveraging` | `volume_average` | volume-weighted nodal averaging |

`compute_material_fields()` without an argument chooses the strategy: lumped
$L^2$ when every nodal lump weight is positive, otherwise patch recovery.
`last_material_field_projection()` returns the strategy applied, or no value
before the first call.

The stress views of a tensor `<prefix>` are `<prefix>_xx` and the other
components, `_trace`, `_mean`, `_pressure`, `_deviatoric_norm`, `_j2`,
`_von_mises`, `_triaxiality` and `_octahedral_shear`; the strain views are the
components, `_trace`, `_volumetric`, `_deviatoric_norm` and `_equivalent`.

The fracture history of the concrete laws is written under the name of its
meaning (`FractureHistoryMeasure`):

| Arrays | Laws | Content |
|---|---|---|
| `qp_sigma_o_peak`, `qp_tau_o_peak` | Ko-Bathe 2D and 3D | most compressive octahedral normal stress and largest octahedral shear stress reached |
| `qp_max_principal_peak`, `qp_max_shear_peak` | crack-band laws | largest $\max(\sigma_1, 0)$ and largest Tresca radius $(\sigma_1-\sigma_3)/2$ reached |

`qp_crack_closed_1..3` are 0/1 flags; a point without that crack is written
as closed (1). The mesh and Gauss-point files carry the field-data string
`schema` = `fall_n.vtk.model/1`.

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

## Output labels and schema

Every enum whose value reaches a file has one label table
(`include/fall_n/util/Label.hh`): `to_string` and `util::from_string` read the same
table, labels are snake_case, and a value outside the table prints as
`unknown`. Integer code arrays in VTK files (`station_role`, `section_role`,
`structural_family`, `crack_state`, `crack_source`) store the row of the table
as Int32, and the field-data string array `<name>_labels` next to them lists
the labels in row order. Each VTK file carries the field-data string `schema`
(`fall_n.vtk.model/1`, `fall_n.vtk.frame/1`, `fall_n.vtk.curve/1`,
`fall_n.vtk.local/1`).

The complete listing of tables, legends, CSV columns and schema ids is
`tests/data/schema.txt`. The test `output_schema` prints it from the tables and
compares it line by line, so a change of an output string shows up there.
