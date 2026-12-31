# Input and output formats

This page lists the files that fall_n reads and writes. The library reads meshes in the Gmsh
MSH 4.1 ASCII format and ground-motion records in four text layouts. It writes CSV files and
VTK XML files, each family with a schema id, and every label it writes comes from one table.
`tests/data/schema.txt` is the authoritative listing of the output strings. The guides
{doc}`../guides/results` and {doc}`../guides/vtk` show how a program produces the outputs.

## Meshes

`fall_n::mesh::msh::DomainBuilder(path, domain)` reads a Gmsh MSH 4.1 ASCII file into an
empty `Domain<3>` and builds its DMPlex. The test `mesh.msh_reader` writes small meshes and
reads them back.

```{literalinclude} ../../tests/mesh/msh_reader.cpp
:language: cpp
:start-at: const auto path = write_mesh("hexahedron.msh",
:end-at: CHECK(domain.num_nodes() == 8);
:dedent: 4
```

### Sections

| Section | Status | Use |
|---|---|---|
| `$MeshFormat` | required | version 4.x with x ≥ 1, file type 0 (ASCII) |
| `$PhysicalNames` | optional | names of the physical groups |
| `$Entities` | optional | the physical groups of each surface and volume entity |
| `$Nodes` | required | one domain vertex per node |
| `$Elements` | required | one cell per element of a 3- or 2-dimensional block |

The reader locates the other sections of the format (`$PartitionedEntities`, `$Periodic`,
`$GhostElements`, `$Parametrizations`, `$NodeData`, `$ElementData`, `$ElementNodeData`,
`$InterpolationScheme`) and does not parse them. It drops every carriage return, so CRLF and
LF line ends read alike.

### Cells

Node tag t becomes the vertex with id t − 1 at the coordinates of the file, without unit
conversion. Every node is a vertex, the edge, face and interior nodes of second-order cells
included. An element of a 3-dimensional block becomes a volume cell with the element tag as
id. An element of a 2-dimensional block becomes a boundary cell. Blocks of dimension 0 and 1
are skipped.

| Gmsh type (code) | Block | fall_n cell | Quadrature |
|---|---|---|---|
| tet4 (4) | volume | `mesh::Simplex<3,3,1>` | `gauss::SimplexRule<3,1>`, 4 points |
| tet10 (11) | volume | `mesh::Simplex<3,3,2>` | `gauss::ConicalProduct<3,3>`, 27 points |
| hex8 (5) | volume | `mesh::Lagrange<3,2,2,2>` | `gauss::Legendre<2,2,2>` |
| hex27 (12) | volume | `mesh::Lagrange<3,3,3,3>` | `gauss::Legendre<3,3,3>` |
| hex20 (17) | volume | `mesh::Serendipity<3,3,2>` | `gauss::Legendre<3,3,3>` |
| quad4 (3) | boundary | `mesh::Lagrange<3,2,2>` | `gauss::Legendre<2,2>` |
| quad9 (10) | boundary | `mesh::Lagrange<3,3,3>` | `gauss::Legendre<3,3>` |
| quad8 (16) | boundary | `mesh::Serendipity<3,2,2>` | `gauss::Legendre<3,3>` |
| tri3 (2) | boundary | `mesh::Simplex<3,2,1>` | `gauss::SimplexRule<2,1>`, 3 points |
| tri6 (9) | boundary | `mesh::Simplex<3,2,2>` | `gauss::SimplexRule<2,2>`, 7 points |

The builder permutes the node order of each Gmsh type into that of the fall_n cell. A volume
cell whose entity belongs to a named physical group takes that name as its group label
(`mesh::Cell::group`). A boundary cell goes into the face group named after the physical group
of its surface, or `surface_<entityTag>` when the surface belongs to no named group. A surface
group and a volume group may share a tag.

### Rejected input

| Input | Error kind |
|---|---|
| a file that cannot be opened | `io` |
| a missing `$MeshFormat`, `$Nodes` or `$Elements`, or its end keyword | `input` |
| a field that is not a number | `input` |
| a `$PhysicalNames` record without a quoted name | `input` |
| a node tag that is not positive | `input` |
| an element record without exactly the node count of its type | `input` |
| a version other than 4.x with x ≥ 1, or a binary file | `unsupported` |
| a node block with parametric coordinates | `unsupported` |
| an element type of a 3- or 2-dimensional block that the table above lacks | `unsupported` |

Each error is a `fall_n::Error` of the given `fall_n::ErrorKind`. The header states three
limitations. The reader finds each keyword by a plain text search from the start of the file,
so a keyword inside a physical name that precedes its section misleads it. The domain stores
nodes in tables sized by the largest id, so sparse node tags cost memory. Point and curve
entities get no group name. Every rank of a distributed domain
reads the whole file ({doc}`../guides/ranks`).

`tests/data/beam_box.msh` is a mesh of this format, a beam of Hex8 cells written by
`tests/data/make_meshes.py`.

## Ground-motion records

`fall_n::bc::Accelerogram` holds the samples (t_i, a_i) of a ground acceleration. Its static
factories read four layouts.

| Factory | Layout | Default scale |
|---|---|---|
| `from_file(path, scale)` | two columns `t a` per line, skipping empty lines, lines that start with `#` and lines whose first two fields do not parse | 1 |
| `from_single_column(path, dt, scale)` | one acceleration per line at the interval `dt` | 1 |
| `from_knet(path, options)` | a K-NET or KiK-net ASCII file {cite:p}`NIED_KNET_KIKNET`, with a header of 17 lines and then integer counts | 0.01, gal to m/s² |
| `from_cosmos(path, scale)` | the acceleration block of a COSMOS Volume 2 record, read as fields 10 characters wide | 0.01, gal to m/s² |
| `from_auto(path, scale)` | the layout guessed from the first non-blank line | 1 |
| `from_vectors(times, accels, name)` | times and accelerations given in memory, without scaling | none |

The scale factor multiplies every value of the file and is the only unit conversion. A record
in g becomes m/s² with 9.81, and a record in gal (cm/s²) with 0.01. The times stay in the unit
of the file, seconds for K-NET and COSMOS. The readers that generate the times start at t = 0
with a constant step, and `from_file` and `from_vectors` keep the given times unchecked.
`from_auto` selects `from_knet` for a first line that contains `Origin Time`, `from_cosmos`
for one that contains `CORRECTED ACCELEROGRAM`, and `from_file` otherwise. Its scale of 1
keeps K-NET values in gal.

`from_knet` reads two header keys. `Sampling Freq(Hz)` gives Δt = 1/f_s, and `Scale Factor`,
written as a numerator in gal over a denominator, gives the acceleration of one count. A value
of either key that does not start with a number throws a `fall_n::Error` of kind `input`. The
default `bc::KnetOptions::scale` of 0.01 writes the record in m/s². The counts carry a constant
offset, which `bc::KnetOptions::baseline` handles.

| `bc::KnetBaseline` | Effect |
|---|---|
| `none` (default) | keeps the counts as they are |
| `pre_event` | subtracts the mean of the first `KnetOptions::pre_event` seconds, 5 by default |
| `record` | subtracts the mean of the whole record |

`from_knet(path, scale)` is the same reader with the given scale and no offset removal. The
test `bc.accelerogram_parsers` checks both baselines on a synthetic record.

```{literalinclude} ../../tests/bc/accelerogram_parsers.cpp
:language: cpp
:start-at: const auto whole = fall_n::bc::Accelerogram::from_knet(
:end-before: REQUIRE(pre_event.num_samples() == whole.num_samples());
:dedent: 4
```

`trim(t_start, t_end)` cuts a window and shifts it to start at t = 0, and `as_time_function()`
gives the piecewise-linear history that a uniform excitation takes ({doc}`api/bc`).

The records of `tests/data/records/` are synthetic. `knet_sine.EW` imitates the K-NET layout
with a sine plus a constant offset of counts, and `cosmos_sine.v2` the COSMOS Volume 2 layout
with a sine. `tests/data/records/make_records.py` writes them, and the README of the folder
gives the signal and the SHA-256 of each file. The two-column record of the tests is written
at run time (`tests/support/records.hh`). Recorded ground motions are never committed. The
tests that read them carry the CTest label `data` and look for them in the directory that
`FALL_N_DATA_DIR` names.

## CSV files

| Family | Writer | Schema id | Columns |
|---|---|---|---|
| recorder | `io::NodeRecorder::write_csv` | `fall_n.csv.recorder/1` | `time`, then `node_<n>_<c>` per channel |
| fiber | `io::FiberRecorder::write_hysteresis_csv` | `fall_n.csv.fiber/1` | `time`, `element`, `point`, `fiber`, `role`, `y`, `z`, `area`, `strain_xx`, `stress_xx` |
| curve | `io::vtk::CurveWriter` | `fall_n.csv.curve/1` | `<x_name>`, `<y_name>`, `step`, `path_parameter` for a series, and `name`, `file`, `abscissa`, `ordinate`, `num_samples` for the index of a bundle |
| xfem cells | `fe2::XfemPatch::write_cell_volumes` | `fall_n.csv.xfem_cells/1` | `site_id`, `element_id`, `plane_id`, `sequence_id`, `status`, `total_volume`, `gauss_positive_volume`, `gauss_negative_volume`, `sampled_positive_volume`, `sampled_negative_volume`, `positive_volume_error`, `interface_area`, `positive_gauss_points`, `negative_gauss_points`, `interface_gauss_points` |
| xfem planes | `fe2::XfemPatch::write_plane_records` | `fall_n.csv.xfem_planes/1` | `site_id`, `plane_id`, `sequence_id`, `source`, `activation_step`, `activation_time`, `point_x`, `point_y`, `point_z`, `normal_x`, `normal_y`, `normal_z`, `criterion_value`, `status` |

A CSV file does not carry its schema id. The id names the layout in `tests/data/schema.txt`,
which lists the columns of the recorder, fiber and XFEM families. The node columns appear there
for node 0, with `node_0_dof_6` as the name of a degree of freedom past the six named ones.

```{literalinclude} ../../tests/data/schema.txt
:language: text
:start-at: csv.fiber
:end-at: node_0_dof_6
```

The values are in the units of the model ({doc}`units`). The recorders write `{:.8e}`, the
fiber coordinates and areas `{:.6e}`, and `CurveWriter` the six significant digits of the
default stream precision.

## VTK files

| Family | Schema id | Writer | Files |
|---|---|---|---|
| model | `fall_n.vtk.model/1` | `io::vtk::ModelExporter`, `io::vtk::write_point_fields` | a mesh and a cloud of integration points, as `.vtu` unstructured grids |
| frame | `fall_n.vtk.frame/1` | `io::vtk::FrameExporter` | a `.vtm` index and the `.vtp` blocks `axis`, `surface`, `sections`, `material_sites`, `fibers` |
| curve | `fall_n.vtk.curve/1` | `io::vtk::CurveWriter` | `.vtt` tables, `.vtp` polylines and a `.vtm` index |
| local | `fall_n.vtk.local/1` | the local-model writer of `fe2` | crack-plane and bar `.vtu` files |

Each file carries the field-data string array `schema` with its id. A `.pvd` collection of
`io::vtk::PvdWriter` lists snapshot files with their times and carries no id. Its entries have a
`part` when a time has several files, one per rank or one per kind. The arrays of
each family are listed in {doc}`../guides/vtk`.

An array that classifies points or cells stores, as Int32, the row of a label table. Its legend
is the field-data string array `<name>_labels`, whose entry k names code k.

| Code array | Files | Table | Labels, in code order |
|---|---|---|---|
| `station_role` | frame, `axis` block | `io::vtk::StationRole` | `end_node`, `integration_point`, `none` |
| `section_role` | frame, `sections` block | `io::vtk::SectionRole` | `end_section`, `integration_point` |
| `structural_family` | frame, mixed models | `io::vtk::StructuralFamily` | `beam`, `shell` |
| `crack_state` | local, crack planes | `io::vtk::CrackState` | `closed`, `open` |
| `crack_source` | local, crack planes | `xfem::PlaneSource` | `unspecified`, `prescribed`, `automatic`, `macro_inferred` |

The legends and the options prefixes appear in the listing as follows.

```{literalinclude} ../../tests/data/schema.txt
:language: text
:start-at: vtk.frame:section_role
:end-before: fall_n.csv.curve/1
```

The option prefixes belong to the inner PETSc solvers. `local_` serves the local models of
`fe2`, `predictor_` the tangent predictor and `asm_` the linear solver of
`solve::Profile::newton_gmres_asm()` ({doc}`../guides/solver-options`).

## Schema ids

```{literalinclude} ../../tests/data/schema.txt
:language: text
:start-at: fall_n.csv.curve/1
```

The number after the slash grows when a name or a meaning of the family changes, and the
change has an entry under "Changed (output)" in the changelog ({doc}`changelog`).

## Label tables

Every enumeration whose value reaches a file has one `constexpr` table of `util::Label` rows,
found by argument-dependent lookup. A table is complete when its texts are distinct
`snake_case` words and row i labels the enumerator of value i, which a `static_assert` on
`util::is_complete` checks at compile time. The table feeds `util::to_string`,
`util::from_string`, `util::code_of`, `util::label_texts` and the VTK legends. A value outside
the table prints as `unknown` and has the code −1. `from_string` accepts the exact texts only.

These tables label the outputs of `fall_n::io`.

| Table | Labels, in code order | Written in |
|---|---|---|
| `io::NodalComponent` | `ux`, `uy`, `uz`, `rx`, `ry`, `rz` | the node columns of the recorder CSV |
| `io::FiberMaterialClass` | `concrete`, `steel`, `unknown` | the `role` column of the fiber CSV |
| `io::vtk::Projection` | `lumped_l2`, `patch_recovery`, `volume_average` | the projection of `ModelExporter` |
| `io::vtk::OutputLevel` | `minimal`, `padded`, `full` | the output level of local models |
| `io::vtk::CrackFilter` | `all`, `visible`, `both` | the crack-plane files of local models |
| `io::vtk::FieldSet` | `damage`, `compact`, `full` | the `qp_*` selection |
| `io::vtk::Placement` | `reference`, `current`, `both` | the placement of local models |

The other tables belong to the material, kinematic, quadrature, solver and two-scale
reports.

| Namespace | Tables |
|---|---|
| `gauss` | `Family` |
| `mesh` | `BiasEnd` |
| `kin` | `FormulationKind`, `StrainMeasure`, `StressMeasure` |
| `mat` | `FiberRole`, `KentParkBranch`, `KoBatheMode`, `PeakMeasure`, `RetentionKind` |
| `rc` | `Zone`, `BarDegree` |
| `xfem` | `PlaneSource`, `SurfaceMeasure`, `TractionMeasure`, `SurfaceTangent` |
| `solve` | `Method`, `LineSearch`, `AdaptiveStatus`, `bordered::NewtonStatus` |
| `fe2` | `Coupling`, `Regime`, `Feedback`, `StopReason`, `Homogenization`, `Correction`, `Regularizer`, `ExchangeStart`, `ResponseStatus`, `TangentMode`, `TangentScheme`, `Norm`, `CheckStatus`, `CondensationStatus`, `LocalKind`, `FailureCause`, `SolveRoute`, `Downscaling`, `Upscaling`, `Station`, `DualForm`, `DualAnchor`, `LocalFamily`, `CellKinematics` |
| `fe2::history` | `Measure`, `Seeding`, `Role`, `Direction` |

## The listing `tests/data/schema.txt`

The file is UTF-8 with LF line ends. Lines that start with `#` are comments. Each other line
holds three tab-separated columns, the family, the owner and the value.

| Family | Owner | Value |
|---|---|---|
| `csv_column` | `csv.fiber`, `csv.recorder.node`, `csv.xfem_cells` or `csv.xfem_planes` | a column name |
| `enum` | the qualified name of the enumeration below `fall_n`, such as `fe2::Coupling` | a label |
| `legend` | `vtk.frame:<array>` or `vtk.local:<array>` | a label of the legend of that code array |
| `option_prefix` | the solver that uses the prefix | a PETSc options prefix |
| `schema` | `csv.<family>` or `vtk.<family>` | a schema id |

Lines are sorted by family, then by owner. The labels of one owner keep their table order, so
line k of an owner is the code k that integer arrays store. `tests/io/schema.cpp` pairs the
name of each `enum` owner with its C++ table. The test `io.schema` prints the listing from the
tables and compares it with the file line by line. On a mismatch it writes the printed listing
to `test_output/io.schema/output_schema.actual.txt` under its working directory. A change of an
output string changes this file in the same commit.
