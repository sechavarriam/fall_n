# fall_n::xfem

`fall_n::xfem` holds the cracked continuum: planar level sets and crack planes, the
shifted-Heaviside enrichment and the layout of the enriched degrees of freedom, the enriched
solid element, the cohesive law of the crack surface, the surface measures of the crack under
each kinematic formulation, and the bars that cross a crack or are tied to the enriched field
{cite:p}`XFEM_Original_Moes1999,XFEM_Moes2000,FriesBelytschko2010_XFEMreview`. It is layer 12 of
the layer table of {doc}`../../dev/style`. The umbrella header is `<fall_n/xfem.hh>`, which
`<fall_n/fall_n.hh>` does not include. The enriched element is experimental beyond small strain
({doc}`../../explanation/limitations`).

## Crack geometry

`PlaneLevelSet` is the signed distance φ(x) = n · (x − x₀) to a planar crack
{cite:p}`ChessaBelytschko2004_LevelSetXFEM`. `CrackPlane` adds its identity and activation data,
and `PlaneSource` records where it comes from. `heaviside` is the signed Heaviside function
H(φ) ∈ {−1, 0, +1}, and `Enrichment` the shifted enrichment ψ_I(x) = H(φ(x)) − H(φ(x_I)) of one
plane. `is_cut` and `mark_enriched` find the cells that a plane cuts and the nodes to enrich.

```{doxygenstruct} fall_n::xfem::PlaneLevelSet
:members:
```

```{doxygenstruct} fall_n::xfem::CrackPlane
:members:
```

```{doxygenenum} fall_n::xfem::PlaneSource
```

```{doxygenstruct} fall_n::xfem::Enrichment
:members:
```

```{doxygenfunction} fall_n::xfem::heaviside
```

```{doxygenfunction} fall_n::xfem::is_cut
```

```{doxygenfunction} fall_n::xfem::mark_enriched
```

## Enriched degrees of freedom

An enriched node carries q_I = [u_x, u_y, u_z, a1_x, a1_y, a1_z, a2_x, …], its displacement and
one enriched vector per plane. The enriched vectors are the field `xfem::EnrichedDisplacement`,
which repeats on a node under the id of each plane (`CrackPlane::id`), the tag of
`fall_n::DofMap`. `enrich` declares it on the masked nodes of a map.

```{doxygenstruct} fall_n::xfem::EnrichedDisplacement
:members:
```

```{doxygenfunction} fall_n::xfem::enrich
```

## The enriched solid

`xfem::Continuum` is a 3D solid element with one enriched vector per plane at every node of a
cut cell. The bulk field is u_h = Σ_I N_I u_I + Σ_p Σ_I N_I (H_p(x) − H_p(x_I)) a_{pI}, the crack
surface of plane p sees the jump ⟦u⟧_p = 2 Σ_I N_I a_{pI}, and it carries a cohesive traction with
its own history per surface point {cite:p}`Wells2001_StrongDiscontinuityCohesive`. It has the
element protocol of `elem::Continuum` and can stand in its place in a model. It takes a
kinematic policy that models `xfem::Formulation`, small strain by default. `ContinuumOptions`
holds its tolerances and tangent choices, `CutCellReport` reports the integration of a cut cell,
and `CrackCandidate` is the plane proposed by the largest principal strain.

```{doxygenclass} fall_n::xfem::Continuum
:members:
```

```{doxygenstruct} fall_n::xfem::ContinuumOptions
:members:
```

```{doxygenenum} fall_n::xfem::EnrichedMass
```

```{doxygenstruct} fall_n::xfem::CutCellReport
:members:
```

```{doxygenstruct} fall_n::xfem::CrackCandidate
:members:
```

```{doxygenconcept} fall_n::xfem::Formulation
```

## Cohesive law

The cohesive law of the crack surface is a scalar damage in the effective separation with
linear or two-line softening (`CohesiveSoftening`), a contact penalty in closure, retained shear
and a shear cap, with secant, consistent or finite-difference tangents (`CohesiveTangent`)
{cite:p}`HillerborgModeerPetersson1976_FictitiousCrack,Wells2001_StrongDiscontinuityCohesive`.
`evaluate_cohesive_law` returns a `CohesiveResponse` from `CohesiveParameters` and the history
`CohesiveCrackVariables`, `cohesive_dissipation` gives the energy per unit area that the law has
dissipated at the history κ, and `make_crack_band` chooses the stiffness by the crack-band
argument {cite:p}`BazantOh1983_CrackBandConcrete`. `Jump` splits a displacement jump ⟦u⟧ into the normal
opening δ_n and the slip δ_t, and `effective_separation` gives the mixed-mode separation that
drives the law.

Besides the members listed below, `CohesiveParameters::shear_retention`, a
`mat::ShearRetention`, sets the retained shear ratio β_s that multiplies the shear stiffness. Its
default gives β_s = max(1 − d, `residual_shear`), floored at 10⁻⁸.

```{doxygenstruct} fall_n::xfem::CohesiveParameters
:members: normal_stiffness, shear_stiffness, tensile_strength, fracture_energy, mode_mixity_weight, contact_stiffness, residual_shear, shear_cap, tangent_mode, softening, kink_ratio, kink_factor
```

```{doxygenstruct} fall_n::xfem::CohesiveCrackVariables
:members:
```

```{doxygenstruct} fall_n::xfem::CohesiveResponse
:members:
```

```{doxygenfunction} fall_n::xfem::evaluate_cohesive_law
```

```{doxygenfunction} fall_n::xfem::cohesive_dissipation
```

```{doxygenfunction} fall_n::xfem::make_crack_band
```

```{doxygenenum} fall_n::xfem::CohesiveSoftening
```

```{doxygenenum} fall_n::xfem::CohesiveTangent
```

```{doxygenstruct} fall_n::xfem::Jump
:members:
```

## Surface measures

Under nonlinear kinematics the crack normal and area ratio depend on the formulation: the
reference normal, the corotated one, or Nanson's relation n da = det F F⁻ᵀ N dA
{cite:p}`BonetWood2008`. `map_area` returns them as an `AreaMap`, and `select_frame` the
`TractionFrame` in which the cohesive law evaluates and the element integrates the traction,
chosen by `TractionMeasure`. These parts are experimental with nonlinear kinematics.

```{doxygenfunction} fall_n::xfem::map_area
```

```{doxygenstruct} fall_n::xfem::AreaMap
:members:
```

```{doxygenfunction} fall_n::xfem::select_frame
```

```{doxygenstruct} fall_n::xfem::TractionFrame
:members:
```

```{doxygenenum} fall_n::xfem::TractionMeasure
```

## Bars across cracks

`RebarBridge` is a one-point element that carries a bar force across a crack through the
enriched jump, with a uniaxial steel law on the strain or a bounded slip law (`SlipParameters`)
on the slip, and a fixed or corotated axis. `EnrichedRebarTie` is a penalty tie between the nodes of
embedded truss bars and the enriched field of their host solid, a residual term
(`elem::ResidualTerm`, {doc}`elem`) that `Model::add_term` registers in the model of the host.
Both act on plane 0 only.

```{doxygenclass} fall_n::xfem::RebarBridge
:members:
```

```{doxygenstruct} fall_n::xfem::SlipParameters
:members:
```

```{doxygenclass} fall_n::xfem::EnrichedRebarTie
:members:
```
