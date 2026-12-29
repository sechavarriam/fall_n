# fall_n::kin

`fall_n::kin` holds the kinematic formulations of the elements. For the continuum it provides
the strain and stress measures with their work-conjugate pairing, the formulations
`kin::SmallStrain`, `kin::TotalLagrangian` and `kin::UpdatedLagrangian` (and the experimental
`kin::Corotational`), the point state that they hand to a constitutive law, and the rotation
of stress and tangent to the assembly frame. The subnamespaces `kin::beam` and `kin::shell`
hold the formulations of the two-node beam and of the flat shell, with the MITC interpolations
of the transverse shear. It is layer 8 of the layer table of {doc}`../../dev/style`. The
umbrella header is `<fall_n/kin.hh>`. {doc}`../../explanation/elements` describes the
elements that use these formulations.

## Measures and work-conjugate pairs

A formulation hands one strain measure to the constitutive law, ε, the Green–Lagrange strain
E or the Almansi strain e, and receives its work conjugate, σ or S
{cite:p}`BonetWood2008,Holzapfel2000`. `are_work_conjugate` tells whether two measures form a
pair and `make_conjugate_pair` returns the pair of a strain measure as a `MeasurePair`, with
the configuration of each measure. The header also declares descriptive types for
configurations, placements and the virtual-work statement of each formulation
(`ConfigurationKind`, `DescriptionKind`, `VolumeMeasureKind`, `CompatibilityKind`,
`VirtualWorkSemantics`, `make_work_semantics`), which `Measures` and `FormulationTraits`
carry.

```{doxygenenum} fall_n::kin::StrainMeasure
```

```{doxygenenum} fall_n::kin::StressMeasure
```

```{doxygenenum} fall_n::kin::FormulationKind
```

```{doxygenstruct} fall_n::kin::MeasurePair
:members:
```

```{doxygenfunction} fall_n::kin::are_work_conjugate
```

```{doxygenfunction} fall_n::kin::make_conjugate_pair
```

## Continuum formulations

A continuum formulation is a policy type that `fall_n::elem::Continuum` takes as a template
argument. The concept `Formulation` lists the members that the element calls, in one of the two
forms `GradientFormulation` and `CellFormulation`, and `FormulationTraits` records the measure pair and the configurations of each formulation at
compile time. `SmallStrain` computes ε = sym(∇u) with the linear matrix B₀ on Ω₀.
`TotalLagrangian` pairs E with S on Ω₀, with B(F) and the initial-stress stiffness K_σ.
`UpdatedLagrangian` pairs e with σ on the current domain Ω, with the spatial B and K_σ
{cite:p}`bathe2014_FiniteElementProcedures,Belytschko2014_NonlinearFEM`. Strain vectors use
engineering shear in the Voigt order (11, 22, 33, 23, 13, 12).

```{doxygenconcept} fall_n::kin::Formulation
```

```{doxygenconcept} fall_n::kin::GradientFormulation
```

```{doxygenconcept} fall_n::kin::CellFormulation
```

```{doxygenconcept} fall_n::kin::NodewiseFormulation
```

```{doxygenstruct} fall_n::kin::FormulationTraits
:members:
```

```{doxygenstruct} fall_n::kin::SmallStrain
:members:
```

```{doxygenstruct} fall_n::kin::TotalLagrangian
:members:
```

```{doxygenstruct} fall_n::kin::UpdatedLagrangian
:members:
```

The corotational continuum formulation is experimental: it has no verification against a
reference solution, and every use of the name raises a compile-time deprecation warning
({doc}`../../explanation/limitations`).

```{doxygentypedef} fall_n::kin::Corotational
```

## Point state and assembly

`evaluate` of a formulation returns an `Evaluation`: the strain–displacement matrix B, the
point strain, F, det F and R. `make_measures` fills a `Measures` from it, the carrier that a
finite-strain constitutive law reads, with the active strain measure, its work conjugate and
the tensors ε, E and e. `assembly_stress_voigt` and `assembly_tangent_matrix` give the stress
and the tangent D (a `VoigtTangent`) that the element contracts with B. They rotate the
corotated stress and tangent to the assembly frame and return those of the other formulations
unchanged. Every continuum formulation starts from the reference gradients ∂N/∂X.
`mesh::Cell::gradients` gives them at a point of the rule of a cell, and `material_gradients` at
any natural point.

```{doxygenstruct} fall_n::kin::Evaluation
:members:
```

```{doxygenstruct} fall_n::kin::Measures
:members:
```

```{doxygenfunction} fall_n::kin::make_measures
```

```{doxygentypedef} fall_n::kin::VoigtTangent
```

```{doxygenfunction} fall_n::kin::assembly_stress_voigt
```

```{doxygenfunction} fall_n::kin::assembly_tangent_matrix
```

```{doxygenfunction} fall_n::kin::material_gradients
```

## Beam formulations

`kin::beam::Formulation` lists the members that the two-node beam `fall_n::elem::Beam` calls
on its kinematic policy. `beam::SmallRotation` is geometrically linear: the reference frame is
the local frame at every state. `beam::Corotational` uses exponential and logarithmic maps of
the rotations with a consistent tangent {cite:p}`Crisfield1991_NLFEA_Vol1`, and keeps the
committed nodal rotations between steps in 3D. Its member `evaluate` has one overload for 2D
and one for 3D, documented in `<fall_n/kin/beam/Corotational.hh>`. `beam::Axes` is the element
frame, the triad of local axes and the chord length, and `beam::NoState` the empty history of
formulations that keep none.

```{doxygenconcept} fall_n::kin::beam::Formulation
```

```{doxygenstruct} fall_n::kin::beam::SmallRotation
:members:
```

```{doxygenstruct} fall_n::kin::beam::Corotational
:members: State, Kinematics, make_axes, reduce, global_force, global_tangent, commit, is_linear, has_geometric_stiffness
```

```{doxygenstruct} fall_n::kin::beam::Axes
:members:
```

```{doxygenstruct} fall_n::kin::beam::NoState
```

## Bar formulations

`kin::truss::Formulation` is the kinematic policy of the bar `fall_n::elem::Truss`. A linear
formulation, `truss::SmallStrain`, uses the small strain on the reference axis. Any other gives
`measure(at)`, the strain of the bar at the stretch of its axis with its derivatives in a
`truss::Measure`, and the element builds its force and its tangent, with the geometric
stiffness, from them. The stretch arrives as a `truss::Stretch`, with λ and with
q = ½(λ² − 1) formed from the displacement gradient, so that a small strain keeps its digits. `truss::Corotational`, `truss::TotalLagrangian`, `truss::Logarithmic` and
`truss::UpdatedLagrangian` follow the motion exactly and differ in the pair of strain and
stress that the law works with {cite:p}`Crisfield1991_NLFEA_Vol1,BonetWood2008`.

```{doxygenconcept} fall_n::kin::truss::Formulation
```

```{doxygenstruct} fall_n::kin::truss::Stretch
:members:
```

```{doxygenstruct} fall_n::kin::truss::Measure
:members:
```

```{doxygenstruct} fall_n::kin::truss::SmallStrain
:members:
```

```{doxygenstruct} fall_n::kin::truss::Corotational
:members:
```

```{doxygenstruct} fall_n::kin::truss::TotalLagrangian
:members:
```

```{doxygenstruct} fall_n::kin::truss::Logarithmic
:members:
```

```{doxygenstruct} fall_n::kin::truss::UpdatedLagrangian
:members:
```

## Shell formulations

`kin::shell::Formulation` lists the members that the flat shell `fall_n::elem::Shell` calls.
`shell::SmallRotation` keeps the element frame at the reference configuration.
`shell::Corotational` is a tag that is not available in fall_n 0.1. The assumed transverse
shear interpolations `MITC4Shear`, `MITC9Shear` and `MITC16Shear` replace only the transverse
shear strains of the 4-, 9- and 16-node elements {cite:p}`bathe2014_FiniteElementProcedures`.
The four-node interpolation is the one of {cite:t}`DvorkinBathe1984`. `in_plane_jacobian`
gives the in-plane Jacobian that the three share.

```{doxygenconcept} fall_n::kin::shell::Formulation
```

```{doxygenstruct} fall_n::kin::shell::SmallRotation
:members:
```

```{doxygenstruct} fall_n::kin::shell::Corotational
```

```{doxygenstruct} fall_n::kin::shell::MITC4Shear
:members:
```

```{doxygenstruct} fall_n::kin::shell::MITC9Shear
:members:
```

```{doxygenstruct} fall_n::kin::shell::MITC16Shear
:members:
```

```{doxygenfunction} fall_n::kin::shell::in_plane_jacobian
```
