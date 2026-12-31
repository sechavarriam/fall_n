# Read results

A program reads the results of an analysis in three ways. It queries the state of the model
after a solve, it attaches observers that the analysis calls after every converged step, and
it writes VTK files for ParaView ({doc}`vtk`). This page covers the queries, the observers of
`fall_n::io` and the CSV files that they write. {doc}`../reference/formats` lists every file
layout, and {doc}`../reference/api/io` gives the full interface.

## Values of the model state

The free functions of `<fall_n/io/query.hh>` read nodal values from a model that is set up.
They hold no state and change nothing in the model.

| Function | Returns |
|---|---|
| `fall_n::io::translation(model, node_id)` | the translation u = (u_x, u_y, u_z) of a node as an `Eigen::Vector3d` [L], with zeros in the components that the node lacks |
| `io::nodal_dof_value(model, vec, node_id, dof)` | one degree of freedom of a node in a `petsc::DofField`, such as `Model::displacement()` or `Model::prescribed()`, and 0 when the node has no such degree of freedom |
| `io::max_translation(model)` | the largest norm ‖u‖ over all nodes [L] |
| `io::max_component(model, comp)` | the largest \|u_x\|, \|u_y\| or \|u_z\| over all nodes for `comp` 0, 1 or 2 [L] |

The node id is the user id, the key of `Domain::node(id)`. The degrees of freedom of a node
are numbered as `io::NodalComponent`, with `ux`, `uy` and `uz` for the translations [L] and
`rx`, `ry` and `rz` for the rotations [rad]. A global vector of an analysis, such as the
velocity that a step event carries, has another layout, so `nodal_dof_value` does not apply
to it.

The example `cube_linear` compares every nodal translation with the exact solution and writes
the nodes of the loaded face to its own CSV file.

```{literalinclude} ../../examples/cube_linear/main.cpp
:language: cpp
:start-after: // Largest difference from the exact field over every node and component [m].
:end-before: // Displacement of the corner (W, H, L), the node farthest from the symmetry planes.
:dedent: 4
```

The same function reads the prescribed values of a model. Here two queued values are written
into it first (`tests/solve/control.cpp`).

```{literalinclude} ../../tests/solve/control.cpp
:language: cpp
:start-at: M.queue_prescribed(1, 0, 0.0015);
:end-at: const auto imposed_3 = fall_n::io::nodal_dof_value(M, M.prescribed(), 3, 0);
:dedent: 4
```

## Observers of a run

An analysis calls its observer after every converged step with a `fall_n::solve::StepEvent`
and the model in its converged state. The event holds the step number, the time and the
displacement and velocity vectors of the engine, which are borrowed for the duration of the
call. The time is the physical time [T] under `DynamicAnalysis` and the load parameter [-]
under `NonlinearAnalysis`.

- The batch entry points, `NonlinearAnalysis::solve_incremental` and `DynamicAnalysis::solve`,
  call `on_start` once before the first step and `on_end` once after the last one.
- The single-step members `step`, `step_until` and `step_n` call only `on_step`.
- `NonlinearAnalysis` calls `on_step` only while its commit rule is
  `solve::CommitRule::automatic`, the default.

`set_observer(obs)` keeps a reference to `obs`, which must outlive the analysis. Any object
with `on_start`, `on_step` and `on_end` qualifies. Several observers go together in one of
two containers.

- `solve::make_composite_observer<ModelType>(a, b, ...)` builds a `solve::Observers`, fixed at
  compile time. It holds copies of its parts, which `get<N>()` and `get<T>()` return after the
  run.
- `solve::ObserverList` owns observers derived from `solve::Observer`. A program fills it
  while it runs, with `add<T>(args...)`.

The observers of `fall_n::io` are class templates on the model type. Each samples the steps
whose number is a multiple of its interval, keeps the samples in memory and writes them when
asked.

| Observer | What it keeps | Output |
|---|---|---|
| `io::NodeRecorder(channels, interval)` | the value of chosen degrees of freedom, each channel a pair `{node, dof}` | `write_csv(path)` |
| `io::FiberRecorder(criterion, classifier, targets, top_n, interval)` | the axial strain ε and stress σ of every fiber of the target elements, classified by a `FiberClassifier` callable | `write_hysteresis_csv(basename)` |
| `io::PeakTracker(interval)` | the largest ‖u‖, \|u_x\|, \|u_y\| and \|u_z\| over nodes and steps, with the time of the x and z peaks | `peaks()` |
| `io::Progress(interval, os)` | nothing, it prints the step, the time and the largest \|u_x\| and \|u_z\| | a line on `os`, `std::cout` by default |

`io::FiberRecorder` does not derive from `solve::Observer`, so it goes into a composite and
not into an `ObserverList`. Its `top(material_class)` ranks the fibers of one class by the
demand ratio that its `solve::FailureCriterion` gives at the final state, and
`write_hysteresis_csv` writes the `top_n` fibers of each class. With `solve::PointDemand` that
ratio is the demand of the criteria that the materials of the fibers carry: build the sections
with `rc::make_section(spec, rc::OnsetStrains{})` and it is the largest strain ratio of each
fiber over the run.

`io::DamageTracker(criterion, interval, top_n)` ranks the elements by the demand ratio of a
criterion at every sampled step, and `ranking()` gives the last one. With `solve::PointDemand`
it serves a model of any element whose materials carry a criterion: fiber beams, continuum
elements, bars and shells. `solve::pause_on_damage<ModelType>(solve::PointDemand{}, limit)`
pauses the run at the first step whose largest demand exceeds the limit.

The recorders log one line at `on_start` and one at `on_end` through `util::log`, which shows
them with `util::set_level(util::Level::info)`. `io::Progress` writes to its stream directly.

Every function that a program calls to write a file creates its folder, and throws `fall_n::Error`
of kind `io` with the name of the file when it cannot be written. What the library writes along a
run, the snapshots of `io::vtk::Recorder` and of the local models of `fe2`, logs a warning instead
and the run goes on.

The comments of the headers state these limitations.

- The peak of `io::FiberRecorder` is the ratio at the final state, not the envelope over the
  run. The recorder keeps every fiber of every target element in memory.
- `io::PeakTracker` does nothing at `on_start`, so a tracker reused for a second run keeps the
  peaks of the first.
- The units "s" and "m" in the line of `io::Progress` are fixed text. The values are in the
  units of the model.

## CSV files

Every recorder writes a header row and one row per sample, with the values in the format
`{:.8e}`. The first column is `time`.

| Writer | Columns |
|---|---|
| `NodeRecorder::write_csv` | `time`, then `node_<n>_<c>` per channel, with `<n>` the node id and `<c>` the label of the degree of freedom (`node_42_ux`), or `node_<n>_dof_<d>` for an index of 6 or more |
| `FiberRecorder::write_hysteresis_csv` | `<basename>_concrete.csv` and `<basename>_steel.csv`, one row per recorded step and fiber, with `time`, `element`, `point`, `fiber`, `role`, `y`, `z`, `area`, `strain_xx`, `stress_xx` |

The values are in the units of the model, which the library does not convert
({doc}`../reference/units`). A fiber file lists the fibers in ranking order within each step,
and its `role` column holds the label of `io::FiberMaterialClass` (`concrete`, `steel`). A
class without fibers writes no file, and unclassified fibers are never written.

`io::vtk::CurveWriter` also writes CSV, for sampled constitutive curves ({doc}`vtk`).

## Schemas and labels

The strings that the library writes, such as column names, VTK array names and labels, form an
output schema apart from the C++ names.

- Each output family has a schema id `fall_n.<family>/1`. A VTK file carries it as the
  field-data string `schema`. A CSV file does not carry it. The constants
  `io::recorder_schema` (`fall_n.csv.recorder/1`), `io::fiber_schema` (`fall_n.csv.fiber/1`)
  and `io::vtk::curve_csv_schema` (`fall_n.csv.curve/1`) name the layout of the CSV files
  instead. The number after the slash grows when a name or a meaning changes, and the change
  has an entry under "Changed (output)" in the changelog.
- Labels are `snake_case`. A value outside a table prints as the one fallback label,
  `unknown`. A key whose unit is fixed carries it as a suffix in SI spelling, such as
  `base_shear_MN`. The columns of the recorders carry no suffix, because their values are in
  the units of the model.
- Each enumeration that reaches a file has one table of `util::Label` rows. The same table
  feeds `util::to_string`, `util::from_string` (exact texts only, no aliases and no case
  folding), `util::code_of` (the row of a value, −1 outside the table) and the legends of the
  VTK code arrays.

`tests/data/schema.txt` lists every label table, VTK legend, CSV column list, option prefix
and schema id, one tab-separated line per value. The test `io.schema`
prints the listing from the tables and compares it line by line with the file, so a change of
an output string fails the test until the file changes with it. {doc}`../reference/formats`
shows the parts of the listing and explains its layout.
