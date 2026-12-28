# fall_n::bc

`fall_n::bc` describes the actions on a model: scalar time histories, nodal loads, prescribed
values, uniform base excitations and initial conditions gathered in a pattern, recorded ground
accelerations, the selectors that pick the nodes to constrain, the displacement protocols of
quasi-static cyclic tests, the consistent nodal forces of a surface traction and the load
combinations of the load cases of a model. It is layer 7
of the layer table of {doc}`../../dev/style`. The umbrella header is `<fall_n/bc.hh>`.

## Time histories and patterns

A `TimeFunction` is a scalar history v(t) that drives a load, a prescribed value or a ground
acceleration. The factories `constant`, `linear_ramp`, `harmonic`, `cosine`, `step`, `pulse`,
`piecewise_linear` and `exponential_decay` build the common ones. `Pattern<dim>` holds the
time-dependent actions of one analysis: `NodalLoad` (a Neumann datum), `Prescribed` (a
Dirichlet datum u_D(t)), `UniformExcitation` (a rigid ground acceleration a_g(t) along one
global axis) and `InitialCondition`. A model keeps a copy of a pattern (`Model::set_pattern`)
and evaluates it at its time, and a `fall_n::DynamicAnalysis` of the model starts from its
initial conditions (`Model::initial_state`).

```{doxygentypedef} fall_n::bc::TimeFunction
```

```{doxygenclass} fall_n::bc::Pattern
:members:
```

```{doxygenstruct} fall_n::bc::NodalLoad
:members:
```

```{doxygenstruct} fall_n::bc::Prescribed
:members:
```

```{doxygenstruct} fall_n::bc::UniformExcitation
:members:
```

```{doxygenstruct} fall_n::bc::InitialCondition
:members:
```

```{doxygenfunction} fall_n::bc::linear_ramp
```

```{doxygenfunction} fall_n::bc::piecewise_linear
```

## Accelerograms

`Accelerogram` holds a sampled ground acceleration: the times t_i, the accelerations
a_i = a_g(t_i) and a name. Its factories read a two-column or a single-column text file, a
K-NET file of the NIED networks {cite:p}`NIED_KNET_KIKNET` or a COSMOS Volume 2 record, or
take vectors. Each reader multiplies the file values by a scale factor, the only unit
conversion. `trim` cuts a time window and `as_time_function` gives the history of a
`UniformExcitation`. `KnetOptions` and `KnetBaseline` choose how `from_knet` scales the counts
and whether it removes their constant offset. The file formats are described in
{doc}`../formats`.

```{doxygenclass} fall_n::bc::Accelerogram
:members:
```

```{doxygenstruct} fall_n::bc::KnetOptions
:members:
```

```{doxygenenum} fall_n::bc::KnetBaseline
```

## Node selectors

`Model::fix` and `Model::prescribe` take a node selector, any callable from a node to `bool`,
and constrain the nodes it selects. `OnPlane`, `BoxSelector` and `SphereSelector` select by
position within a tolerance, `Ids` by user id, and `SelectorAnd`, `SelectorOr` and
`SelectorNot`, built by `select_both`, `select_or` and `select_not`, combine selectors.

```{doxygenstruct} fall_n::bc::OnPlane
:members:
```

```{doxygenstruct} fall_n::bc::BoxSelector
:members:
```

```{doxygenstruct} fall_n::bc::SphereSelector
:members:
```

```{doxygenstruct} fall_n::bc::Ids
:members:
```

```{doxygenfunction} fall_n::bc::select_both
```

```{doxygenfunction} fall_n::bc::select_or
```

```{doxygenfunction} fall_n::bc::select_not
```

## Cyclic protocols

`cyclic_displacement` is the triangular protocol of a quasi-static cyclic test, one or more full
cycles 0 → +A_k → −A_k → 0 per amplitude level k, and `sampled_displacement` a history given by
uniformly spaced samples. Both map the normalized protocol coordinate p ∈ [0, 1] to a
prescribed displacement. `cyclic_segment_count` and `cyclic_step_count` count the segments and
steps of the triangular protocol, and `cyclic_amplitudes_20mm`, `cyclic_amplitudes_50mm` and
`cyclic_amplitudes_100mm` are tables of amplitude levels in meters.

```{doxygenfunction} fall_n::bc::cyclic_displacement
```

```{doxygenfunction} fall_n::bc::sampled_displacement
```

```{doxygenfunction} fall_n::bc::cyclic_step_count
```

## Surface tractions

`apply_traction` adds the consistent nodal forces f_a = ∫_Γ N_a t̄ dA of a uniform traction on
a set of boundary cells into a PETSc force vector {cite:p}`Hughes2000_FEMlinearStaticDynamic`.
`Model::apply_surface_traction` applies a traction to a named group of faces through it.

```{doxygenfunction} fall_n::bc::apply_traction
```

## Load combinations

`LoadCombination` is a list of load cases of a model with their coefficients, such as
1.2 D + 1.6 L. It is a value without a model: `Model::set_load_factors` applies it,
`solve::LoadControl` and `solve::DisplacementControl` scale it along a path and
`LinearAnalysis::solve` takes one ({doc}`../../explanation/solvers`).

```{doxygenstruct} fall_n::bc::LoadCombination
:members:
```
