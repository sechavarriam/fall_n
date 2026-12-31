# fall_n::fe2

`fall_n::fe2` couples a macro beam model to local models of its sections: the two-scale analysis
and its options, the coupled model and the bridge to the macro beams, the data exchanged at a
coupling site, the protocol and the kinds of local models, the relaxation of the two-way
iteration, the executors of the per-site work, the transfer of material history between the
scales (`fe2::history`), and the builder of local domains {cite:p}`FeyelChaboche2000_FE2`. It is
layer 16 of the layer table of {doc}`../../dev/style`, the top layer. The umbrella header is
`<fall_n/fe2.hh>`, which `<fall_n/fall_n.hh>` does not include. The method is explained in
{doc}`../../explanation/two-scales` and the tutorial {doc}`../../tutorials/two-scales` builds
one coupled model.

## The two-scale analysis

`fe2::Analysis` drives a macro solver (`fall_n::NonlinearAnalysis` or `fall_n::DynamicAnalysis`)
and one local model per coupling site. Each local model represents a section integration point
of a macro beam. The macro side drives it with the kinematics of the beam and reads back a
`SectionResponse`: the homogenized resultants f, the section tangent D = ∂f/∂e and the reference
strain e_ref, which the bridge injects into the macro section as the affine law
s(e) = f + D (e − e_ref). `Coupling` chooses the mode of a step: one-way (the local models
follow the macro state and nothing returns), lagged (the responses of one step become the laws
of the next) or two-way (a staggered fixed point between the macro step and the local models,
with a fallback regime when it fails) {cite:p}`KuttlerWall2008_FixedPointFSI`. A step reports a
`CouplingReport`. Only `Regime::strict` with `StopReason::converged` means that the exchange met
its tolerances. A step accepted by the fallback also reports `converged = true`.

The local model of the method differs from the reference: it is a domain of the size of the
member driven by the kinematics of the beam, not a volume element driven by the strain of one
material point, and the scales are coupled by a staggered fixed point over whole macro steps.

```{doxygenclass} fall_n::fe2::Analysis
:members:
```

```{doxygenstruct} fall_n::fe2::AnalysisOptions
:members:
```

```{doxygenstruct} fall_n::fe2::Tolerances
:members:
```

```{doxygenenum} fall_n::fe2::Coupling
```

```{doxygenenum} fall_n::fe2::ExchangeStart
```

```{doxygenenum} fall_n::fe2::Regime
```

```{doxygenstruct} fall_n::fe2::CouplingReport
```

`AnalysisOptions` gathers the safeguards of a coupled step: `PredictorFilter`, `Cutback`,
`AdaptiveRelaxation`, `Regularization`, `JumpLimit`, `GapLimit` and the fallback `Recovery`.
Their members are documented in `<fall_n/fe2/AnalysisOptions.hh>`.

## Coupled model, bridge and sites

`CoupledModel` holds the data of a two-scale problem: the bridge to the macro model and, for
every coupling site, the `Site` and the local model that represents it. `fe2::Analysis` owns one
and drives it. `BeamBridge` is the macro side on a beam model: it reads the section kinematics
that drive the local models (downscaling) and injects their homogenized section law into the
beam sections. `SectionKinematics` is the state of a beam section at one station, sampled by
`sample_section` {cite:p}`Timoshenko1921`. `SectionState` holds the macro generalized strain and
the resultants at a site.

```{doxygenclass} fall_n::fe2::CoupledModel
:members:
```

```{doxygenclass} fall_n::fe2::BeamBridge
:members:
```

```{doxygenstruct} fall_n::fe2::Site
:members:
```

```{doxygenstruct} fall_n::fe2::SectionKinematics
:members:
```

```{doxygenfunction} fall_n::fe2::sample_section
```

```{doxygenstruct} fall_n::fe2::SectionState
:members:
```

```{doxygenstruct} fall_n::fe2::SectionResponse
:members:
```

## Local models

A local model follows the protocol of the concept `LocalModel`: it takes the end-face kinematics
of its host beam (`SectionDrive`), solves its local problem, commits or reverts, keeps
checkpoints and returns a `SectionResponse` for a `SectionRequest`. Optional capabilities, each
named by a concept in `<fall_n/fe2/LocalModel.hh>`, let `fe2::Analysis` reach further members.
The library provides these models:

- `AffineLocal` is an analytic model with the affine law S(e) = b + D e, which exercises the
  coupling against a known operator.
- `ContinuumLocal` is a persistent 3D reinforced-concrete block with Ko–Bathe concrete and
  embedded Menegotto–Pinto bars, configured by `ContinuumLocalOptions`
  {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel,MenegottoPinto1973_SteelHysteresis`.
- `XfemPatch` is a hexahedral concrete patch with planar cohesive cracks of {doc}`xfem`.
  `XfemLocal` drives one persistent patch from the end-face kinematics.
- `ConjugateLocal` wraps another local model and chooses how the macro section state
  reaches it.
- `LocalVariant` is the closed set of models that one site may host, chosen at run time.

```{doxygenconcept} fall_n::fe2::LocalModel
```

```{doxygenconcept} fall_n::fe2::GuessKeeping
```

```{doxygenenum} fall_n::fe2::Upscaling
```

```{doxygenconcept} fall_n::fe2::LawSharing
```

```{doxygenstruct} fall_n::fe2::SectionDrive
:members:
```

```{doxygenstruct} fall_n::fe2::SectionRequest
:members:
```

```{doxygenclass} fall_n::fe2::AffineLocal
:members:
```

```{doxygenclass} fall_n::fe2::ContinuumLocal
```

Besides the members listed below, `ContinuumLocalOptions::first`, a `solve::Steps`, sets the
increments of the first step (15 increments and 6 bisections by default).

```{doxygenstruct} fall_n::fe2::ContinuumLocalOptions
:members: interior, restraint, bond, newton, engine, substep, rescue, trace, tangent, forces, min_opening, vtk
```

```{doxygenstruct} fall_n::fe2::LocalSpec
:members:
```

```{doxygenclass} fall_n::fe2::XfemPatch
```

```{doxygenclass} fall_n::fe2::XfemLocal
```

```{doxygenclass} fall_n::fe2::ConjugateLocal
```

```{doxygenclass} fall_n::fe2::LocalVariant
```

## Relaxation, tangents and executors

The two-way iteration relaxes the section responses between iterations with a `Relaxation`:
`NoRelaxation`, `FixedRelaxation` (constant factor ω) or `Aitken` (dynamic Δ² factor)
{cite:p}`KuttlerWall2008_FixedPointFSI`. `TangentOptions` chooses the section tangent that the
analysis requests from its local models, with `FdTangentOptions` for a finite-difference
tangent. `symmetric_part`, `strain_scale` and `floor_spectrum` operate on the 6 × 6 section
tangent D before it reaches the macro beam. An `Executor` runs the per-site work:
`SerialExecutor` in index order on the calling thread, `OpenMPExecutor` across an OpenMP team,
which the analysis accepts only when `thread_safe_local` is true for the local model type,
because PETSc is not thread safe, and `RankExecutor` across the ranks of a communicator
({doc}`../../guides/ranks`).

```{doxygentypedef} fall_n::fe2::Relaxation
```

```{doxygenstruct} fall_n::fe2::FixedRelaxation
:members:
```

```{doxygenstruct} fall_n::fe2::Aitken
:members:
```

```{doxygenstruct} fall_n::fe2::TangentOptions
:members:
```

```{doxygenfunction} fall_n::fe2::floor_spectrum
```

```{doxygenconcept} fall_n::fe2::Executor
```

```{doxygenclass} fall_n::fe2::SerialExecutor
:members:
```

```{doxygenclass} fall_n::fe2::OpenMPExecutor
:members:
```

```{doxygenclass} fall_n::fe2::RankExecutor
:members:
```

```{doxygenconcept} fall_n::fe2::SiteOwning
```

```{doxygenvariable} fall_n::fe2::thread_safe_local
```

## Local domains

`Coordinator` builds the local continuum domains of the critical beams of a macro model from
their end kinematics (`BeamEnds`): one prismatic box of hexahedra per beam, with embedded
longitudinal bars when requested, and on both end faces the displacement of the Timoshenko end
section. It returns one `LocalDomain` per beam and a `BuildReport`. The transfer is one-way.

```{doxygenclass} fall_n::fe2::Coordinator
:members:
```

```{doxygenstruct} fall_n::fe2::BeamEnds
:members:
```

```{doxygenstruct} fall_n::fe2::LocalDomain
:members:
```

## Material history

`fe2::history` carries the history of material points from a source model to a target model.
A `history::Key` locates a material point by its coupling site, role, indices and position, a
`history::Sample` holds a measure, its work conjugate and optionally the serialized internal
state (`history::StateBytes`, written by `mat::serialize`), and a `history::Ledger` holds the
history carried from the source to the target {cite:p}`Hill1963_ElasticPropertiesReinforcedSolids`.
`history::Comparison` holds the differences between two histories of the same points.

```{doxygenstruct} fall_n::fe2::history::Ledger
:members:
```

```{doxygenstruct} fall_n::fe2::history::Sample
:members:
```

```{doxygenstruct} fall_n::fe2::history::Key
:members:
```

```{doxygenstruct} fall_n::fe2::history::Comparison
:members:
```
