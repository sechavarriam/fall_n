# fall_n::util

`fall_n::util` holds the utilities that every other namespace may use: the message log,
the label tables that write enumerators as text, wall-clock timers and PETSc log stages, the
index maps of tensor-product grids, an OpenMP loop, and values as bytes. It is layer 0 of the
layer table of
{doc}`../../dev/style`, so its headers include no other header of fall_n outside `util`.
The umbrella header is `<fall_n/util.hh>`. The error type `fall_n::Error` and the version
belong to the same layer and live at the root of the library ({doc}`fall_n`).

## Message log

The library reports its diagnostics through one log and does not write to the standard
streams itself. A message has a `Level`, a source and a text. `set_level` chooses the lowest
level that passes and `set_sink` the destination. By default warnings and errors go to
`std::cerr` and the rest is dropped. The functions `debug`, `info`, `warning` and `error`
format a message with `std::format` and deliver it when its level passes.

```{doxygenenum} fall_n::util::Level
```

```{doxygenstruct} fall_n::util::Message
:members:
```

```{doxygentypedef} fall_n::util::Sink
```

```{doxygenfunction} fall_n::util::set_level
```

```{doxygenfunction} fall_n::util::level
```

```{doxygenfunction} fall_n::util::enabled
```

```{doxygenfunction} fall_n::util::set_sink
```

```{doxygenfunction} fall_n::util::log
```

```{doxygenfunction} fall_n::util::debug
```

```{doxygenfunction} fall_n::util::info
```

```{doxygenfunction} fall_n::util::warning
```

```{doxygenfunction} fall_n::util::error
```

## Label tables

Every enumeration whose value reaches an output file declares one `constexpr` table of
`Label` rows, a function `labels(E)` that argument-dependent lookup finds. The concept
`Labelled` recognizes such an enumeration. The same table feeds `to_string`, `from_string`,
the integer codes of VTK code arrays (`code_of`, `label_texts`) and the schema listing of the
test `io.schema`, so each label is written in one place. The `consteval` checks `is_snake`
and `is_complete` let a header assert that its table is well formed.

```{doxygenstruct} fall_n::util::Label
:members:
```

```{doxygenconcept} fall_n::util::Labelled
```

```{doxygenfunction} fall_n::util::to_string
```

```{doxygenfunction} fall_n::util::from_string
```

```{doxygenfunction} fall_n::util::code_of
```

```{doxygenfunction} fall_n::util::label_texts
```

```{doxygenvariable} fall_n::util::unknown_label
```

## Timers and log stages

`TimingRecord` with `ScopedTimer` adds up the time spent in a scope, and `Stopwatch` times
manual start and stop intervals. `Timer` keeps one stopwatch per named section of an
analysis and prints a summary table. The linear, nonlinear and dynamic analyses hold one and
expose it through `timer()`. `ElementTimer` keeps one time per element. The PETSc log stages
of `register_analysis_stages`, made current by `ScopedStage`, group the `-log_view` report of
PETSc by part of the analysis.

```{doxygenclass} fall_n::util::Timer
:members:
```

```{doxygenclass} fall_n::util::Stopwatch
:members:
```

```{doxygenstruct} fall_n::util::TimingRecord
:members:
```

```{doxygenclass} fall_n::util::ScopedTimer
:members:
```

```{doxygenclass} fall_n::util::ElementTimer
:members:
```

```{doxygenstruct} fall_n::util::AnalysisStages
:members:
```

```{doxygenfunction} fall_n::util::register_analysis_stages
```

```{doxygenclass} fall_n::util::ScopedStage
:members:
```

## Grid indices and parallel loops

`flatten` and `unflatten` convert between a flat offset and a multi-index on a
tensor-product grid, with the first index fastest. The tensor-product quadrature rules of
{doc}`gauss` and the Lagrange cells of {doc}`geom` order their points and nodes with them.
`parallel_for` is an OpenMP loop with a static schedule. It catches an exception inside the
parallel region and raises it again on the calling thread. Without OpenMP it runs in order.

```{doxygenfunction} fall_n::util::flatten
```

```{doxygenfunction} fall_n::util::unflatten
```

```{doxygenfunction} fall_n::util::parallel_for
```

## Bytes and type names

`ByteWriter` appends the bytes of values to a buffer in memory, and `ByteReader` takes them back
in the same order and throws at the end of the bytes. They hold the state of a run that will
resume on the same machine, such as a `mat::History` ({doc}`mat`). `type_name` gives the name of
a type for the text of an error.

```{doxygenclass} fall_n::util::ByteWriter
:members:
```

```{doxygenclass} fall_n::util::ByteReader
:members:
```

```{doxygenconcept} fall_n::util::ByteCopyable
```

```{doxygenfunction} fall_n::util::type_name
```
