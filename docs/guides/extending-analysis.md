# Extending the analysis layer

The analysis layer has four extension points: how loading advances, how the
solver is configured, how a run is observed, and — for FE² — what a local
subscale model is. None requires subclassing a driver.

## A custom loading protocol

Incremental drivers advance an external state with a load parameter $p$ through
a *control* object modeling `IncrementalControlPolicy` — a one-method concept:

```cpp
template <typename S, typename ModelT>
concept IncrementalControlPolicy = requires(
    S& scheme, double p, Vec f_full, Vec f_ext, ModelT* model) {
    scheme.apply(p, f_full, f_ext, model);
};
```

`LoadControl` sets $f_{\text{ext}} = p\,f_{\text{full}}$; `DisplacementControl`
scales imposed displacements; `ArcLengthControl` adds the arc-length constraint.
For anything else — a cyclic drift history, a bespoke ramp — you rarely need a
new class: wrap a lambda with `make_control`:

```cpp
auto cyclic = fall_n::make_control(
    [&](double p, Vec f_full, Vec f_ext, auto* model) {
        VecSet(f_ext, 0.0);
        double drift = target_drift_at(p);              // your protocol
        for (auto node : top_nodes) model->update_imposed_value(node, 0, drift);
    });
nl.solve_incremental(num_steps, max_bisections, cyclic);
```

The callable receives the full force vector, the external force vector to fill,
and the model; it prescribes whatever loading you need. This is how the cyclic
validation drivers impose their protocols without new control types.

## A solver strategy

Solver configuration is data, not global state
(→ {doc}`../adr/0007-local-solver-configuration`). `NonlinearAnalysis` takes a
list of `NonlinearSolveProfile`s and tries them in order until one is accepted:

```cpp
nl.set_solve_profiles({
    newton_backtracking_profile(),      // try first
    newton_l2_profile(),                // fallback
});
```

Each profile is a typed value (SNES type, line search, tolerances, KSP/PC,
factor solver). To add a strategy you build a profile; you do not touch the
driver, and you do not write to PETSc's global options database.

## Observing a run

The drivers emit step events through an observer callback (`AnalysisObserver` /
the monitor callback). Attach one to record history, drive live plotting, or
gate behavior — without editing the driver:

```cpp
observer.on_step = [&](const fall_n::StepEvent& ev, auto& model) {
    record(ev.step, ev.t, roof_displacement(model));
};
```

Observation is separable from the solve: the driver calls back at each accepted
step and stays otherwise unaware of what you do with the event.

## A new FE² local subscale model

The most involved extension point. The FE² coordinator drives any type modeling
`LocalModelAdapter` (`reconstruction/LocalModelAdapter.hh`), which is composed
of five capability concepts:

| Sub-concept | The model must be able to |
|---|---|
| `StepSolvableSubscaleModel` | solve one sub-step for an imposed state |
| `CheckpointableSubscaleModel` | capture / restore its state (rollback) |
| `ObservableSubscaleModel` | expose diagnostics / VTK snapshots |
| `SectionDrivenSubscaleModel` | accept imposed section kinematics |
| `SectionEffectiveOperatorProvider` | return the homogenized `SectionHomogenizedResponse` (forces + tangent + strain_ref) |

Modeling all five makes a type a valid local model — the existing continuum
evolver and the managed-XFEM adapter both do. The seam is deliberate
(→ {doc}`../adr/0009-materials-factory-seam`): the coordinator depends on this
concept, never on a concrete RC-continuum model. A future enriched/XFEM or DG
local formulation joins by modeling the same five capabilities. An experimental
`LocalModelHandle` provides a value-semantic type-erased wrapper for storing
heterogeneous local models.

## See also

- The solver families and their semantics: {doc}`../solvers`.
- The FE² coupling picture: {doc}`../multiscale`.
- Why configuration is local: {doc}`../adr/0007-local-solver-configuration`.
