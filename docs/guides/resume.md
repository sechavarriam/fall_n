# Go on with a run that was cut

A long run can end before its end: a power cut, a full disk, a limit of time in a queue. An
analysis can write a restart file as it advances, and the same program goes on from the last file.

Nothing is written unless the program asks for it. The checkpoints with which an analysis undoes a
step that fails stay in memory, with the file or without it, so the speed of the disk weighs only
on the steps that write.

## Write the file

`set_restart` takes a path and the number of accepted steps between two writes.

```cpp
fall_n::NonlinearAnalysis analysis{model};
analysis.set_restart({.path = "pushover.ckpt", .every = 10});
analysis.solve_incremental({.count = 200});
```

Each write replaces the file. The bytes go first to a file beside it, `pushover.ckpt.part`, which
takes its place when it is complete, so a cut during a write leaves the file of the write before.
The directory has to exist.

## Go on

The program builds the same domain, model and analysis, with the same loads and options, and calls
`resume` where it began the path. The run has the same bits as one without the stop. On several
ranks that holds when the linear solver repeats its own bits. MUMPS does not, because it adds the
parts of the ranks in the order in which they arrive, so two runs without a stop already differ by
rounding.

```cpp
fall_n::NonlinearAnalysis analysis{model};
analysis.set_restart({.path = "pushover.ckpt", .every = 10}); // to write again
analysis.resume("pushover.ckpt");
analysis.step_until(1.0);
```

| Analysis | In the run that goes on |
|---|---|
| `NonlinearAnalysis` | `resume(path)`, or `resume(path, law)` with the control law of the run, in place of `begin_incremental` |
| `DynamicAnalysis`, `ExplicitAnalysis` | `resume(path)`, then `step_until` or `step_n` |
| `solve::ArcLength` | `resume(path)`, then `step` or `step_n` |
| `fe2::Analysis` | `begin_incremental` on the macro solver, `initialize()`, and then `resume(path)` |

The test `solve.restart` stops each of them after five of eight steps, goes on from the file of the
third, and compares the end with a run without the stop:

```{literalinclude} ../../tests/solve/restart.cpp
:language: cpp
:start-at: "a run goes on from its restart file with the same bits"
:end-before: a restart file that is not of the run is refused
```

## What the file holds

The file holds the state: the displacement, the load factors, the time, the prescribed values and
the loads, the internal variables of every material point, and what the analysis needs to take the
next step in the same way, such as Δp, u̇ or the direction of the arc. The two-scale analysis adds
the state of every local model, the responses held and the counters of its sites.

It does not hold the program: the mesh, the laws, the options, the observers and the control law
are those of the program that resumes. The files of the recorders are not in it either, and a
recorder starts its file again, so give the run that goes on another output directory.

`resume` refuses a file that does not fit, with an `Error` of kind `io`: one that was cut or
changed, of another analysis, of a model with other elements, laws or number of unknowns, of another
number of ranks, or written by another version of the format. A change that leaves those as they
were, such as the value of E, is not seen.

The bytes are those of one program on one kind of machine. The file resumes a run and is not a
format to exchange or to keep data in ({doc}`results`).

## On several ranks

Every rank writes the state of its part, in a file of its own: `pushover_r0.ckpt`,
`pushover_r1.ckpt` and so on. The run goes on with the same number of ranks and the same division of
the mesh. When one rank cannot write, or the files are of different steps, every rank throws.

## A law or an element of your own

A law whose internal variables are plain numbers needs nothing. One that keeps matrices or vectors
lists them in a member `each_variable`, which {doc}`add-material` shows. An element or a term with
memory lists its fields in the same way ({doc}`add-element`).

Without the list the state still goes back in memory, as a copy, and `set_restart` throws an `Error`
of kind `usage` with the name of the type, before the first step.
