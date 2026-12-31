# VTK output

The writers of `fall_n::io::vtk` turn a model into VTK XML files that ParaView opens. Each
writer serves one kind of model or data. Every data file carries the field-data string
`schema` with the id of its array layout, and a `.pvd` collection lists such files by time.

| Writer | Data | Files | Schema id |
|---|---|---|---|
| `io::vtk::ModelExporter` | continuum models | a mesh `.vtu` and a cloud of integration points `.vtu` | `fall_n.vtk.model/1` |
| `io::vtk::write_point_fields` | the material points of a model | one `.vtu` of vertices | `fall_n.vtk.model/1` |
| `io::vtk::FrameExporter` | beam and shell models | a `.vtm` index with five `.vtp` blocks | `fall_n.vtk.frame/1` |
| `io::vtk::CurveWriter` | sampled constitutive curves | `.vtt` tables, `.vtp` polylines and a `.vtm` index | `fall_n.vtk.curve/1` |
| local-model writer of `fe2` | the continuum local models of a two-scale analysis | mesh, cloud, crack-plane and bar files | `fall_n.vtk.model/1` and `fall_n.vtk.local/1` |
| `io::vtk::PvdWriter` | a time series of any of these files | one `.pvd` collection | none |

The files are written in ASCII. Values are in the units of the model ({doc}`../reference/units`).
{doc}`../reference/formats` lists the schema ids, the code tables and their legends, and
{doc}`results` covers the CSV output and the queries.

## Continuum models

`io::vtk::ModelExporter` reads a model and a displacement vector and keeps no link to an
analysis. The model must outlive the exporter. A snapshot takes four calls.

1. `set_displacement()` records `Model::displacement()` as the nodal field `displacement`.
   `set_displacement(u)` reads another `petsc::DofField` of the model.
2. `compute_material_fields()` collects the strain, the stress and the internal fields of every
   material point and projects the main ones to the nodes.
3. `write_mesh(path)` writes the cells of the domain with the nodal fields. A cell of degree 3 or
   above is written as the linear cells between its nodes.
4. `write_gauss_points(path)` writes one vertex per integration point with its fields.

### Arrays

The mesh file holds the point data `displacement` and the `nodal_*` fields, and the cell data
`local_x`, `local_y` and `local_z` after `set_local_axes(e_x, e_y, e_z)`. The cloud file holds
`displacement` interpolated at the points with the shape functions, the `qp_*` fields that
`point_fields()` selects and, after `set_gauss_metadata(site_id, parent_element_id,
material_id)`, the arrays `gauss_id`, `element_id`, `material_id`, `site_id` and
`parent_element_id`.

A symmetric tensor with the prefix `P` gives the array `P_voigt` with all components, one
array `P_<c>` per component and a set of scalar views.

- The components are `xx`, `yy`, `zz`, `yz`, `xz`, `xy` in 3D, `xx`, `yy`, `xy` in 2D and
  `xx` in 1D. Strain shears are engineering shears γ = 2ε_ij.
- The stress views are `P_trace`, `P_mean`, `P_pressure`, `P_deviatoric_norm`, `P_j2`,
  `P_von_mises`, `P_triaxiality` and `P_octahedral_shear`.
- The strain views are `P_trace`, `P_volumetric`, `P_deviatoric_norm` and `P_equivalent`.
- The tensors are `qp_strain`, `qp_stress` and `qp_plastic_strain` on the cloud, and
  `nodal_strain`, `nodal_stress` and `nodal_plastic_strain` on the mesh.

The mean stress is σ_m = tr σ / dim, the pressure is p = −σ_m and the triaxiality is
η = σ_m / σ_vm, set to 0 when σ_vm ≤ 1e-30. In 3D the views are invariants of σ. In 1D and 2D
they come from the dim × dim tensor alone, so they are not the invariants of the
three-dimensional state of a bar, of plane stress or of plane strain.

The scalars `qp_equivalent_plastic_strain` and `qp_damage` have the nodal projections
`nodal_equivalent_plastic_strain` and `nodal_damage`. The crack arrays are `qp_num_cracks` and,
for k = 1, 2, 3, `qp_crack_normal_k` (three components), `qp_crack_strain_k` and
`qp_crack_closed_k` (1 closed, 0 open, and 1 for a crack slot without a closure flag). The
fracture history comes in two pairs. `qp_sigma_o_peak` and `qp_tau_o_peak` hold the octahedral
history of the Ko–Bathe laws, and `qp_max_principal_peak` and `qp_max_shear_peak` the principal
history of the crack-band laws. Each optional array is written only when some point carries
it, and `add_crack_defaults()` adds the damage and crack arrays with neutral values, so that
every model writes the same set.

A law may export fields that the library does not name. It writes them into a
`mat::FieldSink` under a name of its choice, through a function `fields(variables, sink)` next
to its internal variables. The cloud then holds the array `qp_` and that name, with the
components that the law wrote, after the arrays above. A point that does not write the field
has 0 there. These arrays are not projected to the mesh, and only `FieldSet::full` writes them.
A field written under one of the names above without its prefix, such as `damage`, is that
field: it takes the array, the projection and the readers of the library.

The strain and stress are the pair that the element stores. They are (ε, σ) for small strain,
(E, S) for the total Lagrangian formulation, the corotated (ε, σ) for the corotational formulation
and (e, σ) for the updated Lagrangian formulation.

### Projection to the nodes

`compute_material_fields` takes an optional `io::vtk::Projection`.

| Value | Method |
|---|---|
| `lumped_l2` | lumped L2 projection, f_I = Σ_g N_I w_g J_e f_g / Σ_g N_I w_g J_e over the elements around node I |
| `patch_recovery` | weighted least-squares polynomial fit to the integration-point values around each node, evaluated at the node |
| `volume_average` | average of the element means, weighted by element measure |

J_e is the measure density of the cell, |det J| for a volume cell, and Σ_g N_I w_g J_e is the
nodal lump weight. Without an argument the exporter uses `lumped_l2` when every element has
positive nodal lump weights and `patch_recovery` otherwise. It uses `volume_average` when the element type has no
cell, and always for type-erased elements. The patch recovery fits all the integration points
of the patch, weighted by their quadrature measure, with a complete quadratic whatever the
element degree. The recovered value therefore has no superconvergence property.

The nodal scalar views are computed from the projected nodal tensor, not projected themselves.
For a nonlinear view such as `von_mises` the two orders differ, so compare a `nodal_*` view
with its `qp_*` counterpart with that in mind.

### Placement and field selection

- `set_transform(x0, Q)` writes every point X at x₀ + Q X and rotates the displacements set
  after the call by Q. `set_offset(v)` adds a uniform translation to the displacement.
- `set_current_points(true)` writes the points at x₀ + Q X + u and the `displacement` arrays as
  zero, so a Warp By Vector filter does not move them twice.
- `set_point_fields(io::vtk::FieldSet)` selects the `qp_*` arrays: `damage` (equivalent
  plastic strain, damage and cracks), `compact` (the damage set with the von Mises, mean and
  octahedral shear stress, the normal stresses and strains, and the equivalent and volumetric
  strain) or `full`, the default.

The header states these limitations. The mesh and the cloud are built by the first call that
needs them and keep their point positions afterwards, so with current coordinates an exporter
serves one state only. `clear_fields()` drops every field and keeps the grids, which suits
another state at reference positions. An optional field present at some points only is
appended in point order without gaps, so its values do not stay on their points.

`io::vtk::write_point_fields(path, model)` writes the stress and strain in Voigt order, the
extreme principal stresses and strains, the damage and the first crack of every material
point of a model, without the VTK library. A field that a law writes under a name of its own
goes to the array `qp_` and that name, as in the cloud of `ModelExporter`.

Every writer creates the folder of its file and throws `fall_n::Error` of kind `io`, with the name
of the file, when it cannot be written. `io::vtk::Recorder` and the local models of `fe2`, which
write along a run, log a warning instead, and the run goes on (`tests/io/unwritable.cpp`).

## Beam and shell models

`io::vtk::FrameExporter` writes a model of beams, shells or both as a multiblock. Its template
arguments are the model type, the outline of the beam sections, `io::vtk::RectangleOutline<1>`
by default, and the samples through the shell thickness, `io::vtk::ThicknessSamples<3>` by
default. `write(path)` writes the index `path` (`.vtm`) and, next to it, one `.vtp` file per
block named `<stem>_<block>.vtp`. The blocks come in this order.

| Index | Block | Beams | Shells |
|---|---|---|---|
| 0 | `axis` | one polyline per element through ξ = −1, the integration points and ξ = 1 | the boundary of each element on the mid-surface |
| 1 | `surface` | the section outline swept along each element | the bottom and top faces |
| 2 | `sections` | one outline polygon per station | one line through the thickness samples at each integration point |
| 3 | `material_sites` | one vertex per integration point | one vertex per integration point |
| 4 | `fibers` | one vertex per fiber of each fiber section | an empty block |

A block that the model lacks, such as the fibers of a shell model, is a data set without
points whose field data holds `block_present` = 0. Points sit at their reference positions in
global coordinates. The point array `displacement` holds the displacement in global
components and is the active vector of each block, so a Warp By Vector filter draws the
deformed shape. The other arrays refer to the local axes of the element frame, and NaN marks a
missing value.

| Arrays | Meaning |
|---|---|
| `section_y`, `section_z`, `thickness_offset` | coordinates of a ring point in the section axes, and the distance from the shell mid-surface |
| `axial_strain`, `curvature_y`, `curvature_z`, `shear_y`, `shear_z`, `twist_rate` | the beam section strain |
| `axial_force`, `shear_force_y`, `shear_force_z`, `moment_y`, `moment_z`, `torque` | the beam resultants N, V_y, V_z, M_y, M_z, T, at integration points only |
| `membrane_11`, `membrane_22`, `membrane_12`, `curvature_11`, `curvature_22`, `curvature_12`, `shear_13`, `shear_23` | the shell generalized strain |
| `strain_xx`, `strain_yy`, `gamma_xy`, `gamma_xz` | the point strains, γ engineering |
| `elastic_stress_xx`, `elastic_stress_yy`, `elastic_stress_xy`, `elastic_stress_xz` | elastic estimates from those strains, not the stresses of the section laws |
| `fiber_y`, `fiber_z`, `fiber_area`, `fiber_strain_xx`, `fiber_stress_xx` | the fiber state of the section |
| `station_role`, `section_role` | integer codes with the legends `station_role_labels` and `section_role_labels` |

`set_yield_strain(eps_y)` adds the yield measures `yield_ratio`, `max_fiber_strain`,
`min_fiber_strain` and `num_yielded_fibers` to the material sites, and `yield_ratio`, `yielded`,
`element_id` and `integration_point_id` to the fibers. Every fiber, concrete included, is
compared with that one strain ε_y. `set_displacement(u)` selects the `petsc::DofField` that `write`
reads, and `write(path, accessor)` takes the local degrees of freedom of each element from a
callable instead.

A `fall_n::FrameModel<3>` may mix beams and shells. Its exporter writes the union of
the arrays in every block, adds the code array `structural_family` with the legend
`structural_family_labels`, and checks that every array has one tuple per point. It accepts
`elem::Beam<mat::Timoshenko3D, 3>` with the small-rotation or the corotational formulation,
`elem::TimoshenkoBeam` with 2, 3 or 4 nodes and the MITC4, MITC9 and MITC16 shells. It throws
a `fall_n::Error` of kind `unsupported` for any other element type.

The test `io.frame_exporter` writes one beam element and reads the multiblock back.

```{literalinclude} ../../tests/io/frame_exporter.cpp
:language: cpp
:start-after: const auto output_path = fall_n::test::out_dir("io.frame_exporter") / "beam.vtm";
:end-before: auto* fibers = multiblock->GetNumberOfBlocks() > 4
:dedent: 4
```

The same test reads a code array and its legend.

```{literalinclude} ../../tests/io/frame_exporter.cpp
:language: cpp
:start-after: // Role arrays store Int32 ordinals; the legend in the field data names them.
:end-before: const std::vector<std::string> frame_schema{"fall_n.vtk.frame/1"};
:dedent: 4
```

The header states these limitations. The material sites take their displacement from the
local degrees of freedom, so for a corotational element they lack its rigid motion. The fiber
strain and stress are those that the section evaluates at the strain it stores, from the
committed fiber histories, not at the strain of the exported degrees of freedom.

## Integer codes and legends

An array that classifies points or cells stores, as Int32, the row of a label table
(`util::code_of`). The field data holds next to it the string array `<name>_labels`, whose
entry k names code k, so a reader maps codes to words without fall_n. The code arrays are
`station_role`, `section_role` and `structural_family` in the frame blocks, and `crack_state`
and `crack_source` in the crack-plane files of local models. {doc}`../reference/formats`
lists their labels.

## Time series

`io::vtk::PvdWriter` writes a ParaView collection, the XML file that lists snapshot files
with their times, so that ParaView plays them as a time series. A snapshot may be any VTK XML
file. `snapshot_filename(step)` gives `<base>_<step>.vtu` with the step padded to six
digits, `add(time, file)` registers a snapshot and `write()` writes `<base>.pvd` with paths
relative to its directory (`tests/io/pvd_writer.cpp`). A snapshot of several files goes in with
`add_parts(time, files)`, which numbers them as the parts of one time, so that ParaView shows them
together.

```{literalinclude} ../../tests/io/pvd_writer.cpp
:language: cpp
:start-after: auto base = (tmp / "simulation").string();
:end-before: // Check that the .pvd file was created
:dedent: 4
```

`io::vtk::Recorder` is an observer that writes a snapshot every few steps during a run
({doc}`results`). A factory builds the exporter of each snapshot from the model, such as a
lambda that returns a `FrameExporter`. The files are `<dir>/<base>_<step>.vtm`, a final
snapshot `<dir>/<base>_final.vtm` and the collection `<dir>/<base>.pvd`, which does not list
the final snapshot.

## Constitutive curves

`io::vtk::CurveWriter` writes `io::vtk::Curve` series, each a name, the names of its two axes
and a list of `mat::CurveSample`. Every file of a series has the arrays or columns of the two
axes, `step` and `path_parameter`.

- `write(curve, path)` writes a `.vtt` table, a `.vtp` polyline or a `.csv` table, chosen by
  the extension.
- `write_multiblock(curves, path)` writes one polyline per series and a `.vtm` index, for a 3D
  view.
- `write_all(curves, prefix)` writes a chart bundle with one table `<stem>_<name>.vtt` per
  series, the index `<stem>_index.csv` and the ParaView script `<stem>_paraview_chart.py`,
  which shows every table in one XY chart.

The test `io.curve_writer` samples three uniaxial laws and writes their bundle.

```{literalinclude} ../../tests/io/curve_writer.cpp
:language: cpp
:start-after: const auto chart_path = output_dir / "material_hysteresis_curves_paraview_chart.py";
:end-before: CHECK(std::filesystem::exists(index_path));
:dedent: 4
```

The CSV of a series is written with six significant digits, the default precision of the
stream.

## Local models of a two-scale analysis

The continuum local models of `fe2` write their snapshots through `io::vtk::ModelExporter`
and add crack-plane and bar files, which carry `fall_n.vtk.local/1`. `fe2::VtkOptions` chooses
the content.

| Field | Values | Default |
|---|---|---|
| `level` | `io::vtk::OutputLevel`: `minimal` (the mesh only), `padded` (every file, with neutral damage and crack arrays where a law has none) or `full` (every file without padding) | `full` |
| `crack_filter` | `io::vtk::CrackFilter`: `all`, `visible` or `both` crack-plane files | `both` |
| `point_fields` | `io::vtk::FieldSet`, as for `ModelExporter` | `full` |
| `placement` | `io::vtk::Placement`: `reference`, `current` or `both` | `reference` |
| `volume_fields` | `false` keeps only the geometry, the crack planes and the bars | `true` |
| `interval` | `fe2::ContinuumLocal` writes a snapshot every `interval` steps, none for a value ≤ 0 | 1 |

`io::vtk::parse_output_level` reads an `OutputLevel` from the value of a command-line option.
The files of site s at step n start with `local_<s>_step_<n>`, and four collections
`local_<s>_{mesh,gauss,cracks,rebar}.pvd` list them. The crack-plane files of a time are the
parts of its entry, and so are the bar lines and tubes. The crack-plane files hold one
quadrilateral per crack with its opening, its normal, the code `crack_state` (`closed`, `open`) and
the code `crack_source`. The bar files hold the axial stress and strain of each bar cell and
its bond-slip fields. {doc}`../explanation/two-scales` describes the local models.

The array `steel_stress_ratio` of the bar files is |σ|/f_y, with the f_y of
`fe2::LocalSpec::rebar_fy`, 420 by default. A program that gives the local model its own steel law
writes the f_y of that law there.
