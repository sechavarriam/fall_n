# fall_n::io

`fall_n::io` writes results: observers that record nodal and fiber histories as CSV,
queries of nodal values, and the VTK export of continuum, beam and shell models for ParaView in
the subnamespace `io::vtk`, with the schema ids and code legends of the files. It is layer 15 of
the layer table of {doc}`../../dev/style`. The umbrella header is `<fall_n/io.hh>`. The guides
{doc}`../../guides/results` and {doc}`../../guides/vtk` show how to use these types, and
{doc}`../formats` lists the columns and arrays of the files.

## Recorders

The recorders follow the observer protocol of {doc}`solve`: an analysis calls them after every
converged step, and they sample every `interval` steps. `FiberRecorder` and `DamageTracker` do
not derive from `solve::Observer`, so they go in a `solve::Observers` composite and not in a
`solve::ObserverList`. `NodeRecorder` records chosen nodal degrees of freedom and
writes them as CSV. `FiberRecorder` records the axial strain and stress of the fibers of chosen
fiber-section elements and writes, per material class, the histories of the fibers with the
largest demand ratio {cite:p}`Spacone1996_FibreBeamColumnModel`. `PeakTracker` keeps the
envelope of the nodal translations, and `Progress` prints one line per sample to a stream.
`DamageTracker`, declared in `<fall_n/io/DamageTracker.hh>`, evaluates a criterion of the
elements of the model (a `solve::ElementCriterion`, such as `solve::PointDemand`) on every
element and ranks the elements by their demand ratio, in a model of fiber beams, of continuum
elements, of bars or of shells. It
keeps no envelope: with `solve::PointDemand` and materials that carry `mat::Envelope`, the
ranking of every step is already the one of the largest demand so far.

```{doxygenclass} fall_n::io::NodeRecorder
:members:
```

```{doxygenenum} fall_n::io::NodalComponent
```

```{doxygenclass} fall_n::io::FiberRecorder
:members:
```

```{doxygenenum} fall_n::io::FiberMaterialClass
```

```{doxygenclass} fall_n::io::PeakTracker
:members:
```

```{doxygenclass} fall_n::io::Progress
:members:
```

```{doxygenclass} fall_n::io::DamageTracker
:members:
```

## Queries

`translation`, `reaction`, `nodal_dof_value`, `max_translation` and `max_component` read nodal
values from the state of a model. They hold no state and commit nothing. `reaction` assembles
the internal force of the elements that hold the node, so it reads support reactions without
the order of the degrees of freedom of an element. The observers and post-processing code call
them.

```{doxygenfunction} fall_n::io::translation
```

```{doxygenfunction} fall_n::io::reaction
```

```{doxygenfunction} fall_n::io::nodal_dof_value
```

```{doxygenfunction} fall_n::io::max_translation
```

```{doxygenfunction} fall_n::io::max_component
```

## VTK export of continuum models

`vtk::ModelExporter` writes a continuum `fall_n::Model` as a mesh file with the displacement and
nodal fields, and a cloud of integration points with the strain, stress and internal fields of
every material point. Integration-point fields reach the nodes by the method that `Projection`
selects: lumped L2 projection, weighted least-squares patch recovery or volume averaging.
`write_point_fields` writes the constitutive state of every integration point to an ASCII VTK
file without the VTK library.

```{doxygenclass} fall_n::io::vtk::ModelExporter
:members:
```

```{doxygenenum} fall_n::io::vtk::Projection
```

```{doxygenfunction} fall_n::io::vtk::write_point_fields
```

## VTK export of beam and shell models

`vtk::FrameExporter` writes a beam or shell model as a `.vtm` multiblock index with the five
polydata blocks `axis`, `surface`, `sections`, `material_sites` and `fibers`. A partial
specialization serves the mixed models of `elem::StructuralElement`. `Reduction` recovers the
point fields of each element family from its local degrees of freedom. The exporter sweeps an
`Outline` (`RectangleOutline`, `CircleOutline`) along a beam axis to draw the beam as a solid,
and draws `Thickness` samples (`ThicknessSamples`) through a shell.

```{doxygenclass} fall_n::io::vtk::FrameExporter
:members:
```

```{doxygenconcept} fall_n::io::vtk::Outline
```

```{doxygenclass} fall_n::io::vtk::RectangleOutline
:members:
```

```{doxygenclass} fall_n::io::vtk::CircleOutline
:members:
```

```{doxygenconcept} fall_n::io::vtk::Thickness
```

```{doxygenclass} fall_n::io::vtk::ThicknessSamples
:members:
```

## Series and curves

`vtk::Recorder` is the observer that writes a VTK snapshot of the model every few steps and at
the end of the run, through an exporter chosen by a template argument, and a `PvdWriter`
collection that lists the snapshots by time so that ParaView plays them as a series.
`CurveWriter` writes sampled constitutive curves (`Curve`, a named series of `mat::CurveSample`)
as VTK tables, polylines or CSV.

```{doxygenclass} fall_n::io::vtk::Recorder
:members:
```

```{doxygenclass} fall_n::io::vtk::PvdWriter
:members:
```

```{doxygenclass} fall_n::io::vtk::CurveWriter
:members:
```

```{doxygenstruct} fall_n::io::vtk::Curve
:members:
```

## Schemas and legends

The VTK files of the exporters carry a field-data array `schema` with one of the ids
`model_schema_id`, `frame_schema_id`, `curve_schema_id`, `local_schema_id` or `point_schema_id`.
An enumeration written to a file becomes an integer code array with a legend array of its labels
(`StationRole`, `SectionRole`, `StructuralFamily`, `CrackState`), written by `make_code_array`,
`push_code` and `add_legend`. The CSV files carry their own layout ids: `recorder_schema`,
`fiber_schema` and `curve_csv_schema`. `OutputLevel`, `CrackFilter`, `FieldSet` and `Placement`
choose the VTK output of the local models of {doc}`fe2`.

```{doxygenvariable} fall_n::io::vtk::schema_ids
```

```{doxygenenum} fall_n::io::vtk::StationRole
```

```{doxygenenum} fall_n::io::vtk::SectionRole
```

```{doxygenenum} fall_n::io::vtk::StructuralFamily
```

```{doxygenvariable} fall_n::io::recorder_schema
```

```{doxygenvariable} fall_n::io::fiber_schema
```

```{doxygenenum} fall_n::io::vtk::OutputLevel
```
