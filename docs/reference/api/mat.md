# fall_n::mat

`fall_n::mat` holds the constitutive side of the library: the constitutive spaces and their
strain and stress measures, the concepts of a law, the laws of concrete and steel, plasticity,
hyperelasticity and finite-strain damage, the elastic and fiber sections of beams and shells,
and the instance and stress update that the type-erased `fall_n::Material` holds at a material
point. It is layer 9 of the layer table of {doc}`../../dev/style`, the layer that also holds
`fall_n::Material` ({doc}`fall_n`). The umbrella header is `<fall_n/mat.hh>`. The laws are
explained in {doc}`../../explanation/materials` and the handling of their state in
{doc}`../../explanation/state`.

## Constitutive spaces and measures

A constitutive space is a tag type that pairs a strain measure with its work conjugate.
`ContinuumSpace` uses the Voigt vectors `Strain<N>` (with engineering shear γ_ij = 2ε_ij) and
`Stress<N>` {cite:p}`Belytschko2014_NonlinearFEM`. `BeamSpace` uses the generalized strains
`BeamStrain` and the resultants `BeamResultants` of a cross-section {cite:p}`Timoshenko1921`, and
`ShellSpace` uses `ShellStrain` and `ShellResultants` of a Mindlin–Reissner shell
{cite:p}`zienkiewicz2`. Laws, material points and elements are written against the named
spaces below.

```{doxygenclass} fall_n::mat::ContinuumSpace
:members:
```

```{doxygenclass} fall_n::mat::BeamSpace
:members:
```

```{doxygenclass} fall_n::mat::ShellSpace
:members:
```

```{doxygentypedef} fall_n::mat::Uniaxial
```

```{doxygentypedef} fall_n::mat::Plane2D
```

```{doxygentypedef} fall_n::mat::Solid3D
```

```{doxygentypedef} fall_n::mat::Timoshenko2D
```

```{doxygentypedef} fall_n::mat::Timoshenko3D
```

```{doxygentypedef} fall_n::mat::EulerBernoulli2D
```

```{doxygentypedef} fall_n::mat::Shell3D
```

```{doxygenclass} fall_n::mat::Strain
```

```{doxygenclass} fall_n::mat::Stress
```

## Law concepts

A constitutive space names a strain type and a stress type that form a `ConjugatePair`. A law
on a space is a functional: on a const law, `respond(in, out)` takes the strain K and the
committed internal variables αₙ and gives the stress T, the variables αₙ₊₁ after the increment
and, when requested, the tangent D = ∂T/∂K
{cite:p}`SimoHughes1998_ComputationalInelasticity`. The law keeps no state. `LawInput` and
`LawOutput` are the two aggregates of that call, and a part that the law does not declare is
absent from them: the internal variables (`variables_type`), what the law reads from the host
of the point (`host_context_type`), the kinematic carrier (`measures_type`) and the data that
a trial keeps (`trial_data_type`). `LinearizableLaw` adds `linearize`, the tangent of a trial
that `respond` already solved. `LawStatus` says whether the law found a solution, and
`check_law` verifies on a strain path the rules that the compiler cannot check.

```{doxygenconcept} fall_n::mat::ConstitutiveLaw
```

```{doxygenconcept} fall_n::mat::LinearizableLaw
```

```{doxygenstruct} fall_n::mat::LawCause
:members:
```

```{doxygenstruct} fall_n::mat::LawInput
:members:
```

```{doxygenstruct} fall_n::mat::LawOutput
:members:
```

```{doxygenstruct} fall_n::mat::LawTrial
:members:
```

```{doxygenenum} fall_n::mat::LawStatus
```

```{doxygenconcept} fall_n::mat::ConstitutiveSpace
```

```{doxygenconcept} fall_n::mat::KinematicMeasure
```

```{doxygenconcept} fall_n::mat::ConjugateStress
```

```{doxygenconcept} fall_n::mat::ConjugatePair
```

```{doxygenfunction} fall_n::mat::check_law(const LawType &law, std::span<const typename LawType::space_type::strain_type> path, const LawCheckOptions &options, const HostContextOf<LawType> &context)
```

```{doxygenfunction} fall_n::mat::check_law(const LawType &law, std::span<const typename LawType::space_type::strain_type> path, const LawCheckOptions &options)
```

## Elastic laws and sections

`LinearElastic3D` fills the 6 × 6 tangent D of an isotropic solid from E and ν, and
`LinearElastic1D` is the uniaxial law σ = E ε. `ElasticSection3D` and `ElasticSection2D` are
the uncoupled elastic sections of a Timoshenko beam, with six and three generalized strains,
built from E, G, A, I_y, I_z, J and the shear correction factors. `ElasticShellSection` fills the
8 × 8 block-diagonal tangent of a homogeneous isotropic shell from E, ν, the thickness and the
shear correction factor {cite:p}`Oñate2013_StructuralFEM2`. `shear_modulus` returns
G = E / (2 (1 + ν)).

```{doxygenclass} fall_n::mat::LinearElastic3D
:members:
```

```{doxygentypedef} fall_n::mat::LinearElastic1D
```

```{doxygenclass} fall_n::mat::ElasticSection3D
:members:
```

```{doxygenstruct} fall_n::mat::Section3DParameters
:members:
```

```{doxygenclass} fall_n::mat::ElasticSection2D
:members:
```

```{doxygenstruct} fall_n::mat::Section2DParameters
:members:
```

```{doxygenclass} fall_n::mat::ElasticShellSection
:members:
```

```{doxygenstruct} fall_n::mat::ShellParameters
:members:
```

```{doxygenfunction} fall_n::mat::shear_modulus
```

## Plasticity

`Plasticity` is a rate-independent small-strain plasticity law composed from a yield
criterion, a hardening law, a flow rule, a yield function and a return algorithm, for the
three-dimensional space and for uniaxial stress. It implements the elastic predictor, the
plastic corrector and the consistent tangent of J₂ flow theory
{cite:p}`SimoHughes1998_ComputationalInelasticity,SimoTaylor1985_ConsistentTangent`.
`J2Plasticity` names the composition of `VonMises`, `LinearIsotropicHardening` and
`AssociatedFlow`, and `J2Variables` its state. The return algorithms are `RadialReturn` (closed-form
multiplier), `NewtonReturn` (Newton on the scalar consistency equation) and `ProblemReturn`
(any local problem). `EquivalentYield` is the default yield function f = q − σ_y, and
`ElasticTrial` and `PlasticVariables` carry the trial state and the internal variables.

```{doxygenclass} fall_n::mat::Plasticity
:members:
```

```{doxygenstruct} fall_n::mat::PlasticityParameters
:members:
```

```{doxygentypedef} fall_n::mat::J2Plasticity
```

```{doxygentypedef} fall_n::mat::J2Variables
```

```{doxygenstruct} fall_n::mat::VonMises
:members:
```

```{doxygenclass} fall_n::mat::LinearIsotropicHardening
:members:
```

```{doxygenstruct} fall_n::mat::AssociatedFlow
:members:
```

```{doxygenstruct} fall_n::mat::RadialReturn
:members:
```

```{doxygenconcept} fall_n::mat::YieldCriterion
```

```{doxygenconcept} fall_n::mat::HardeningLaw
```

```{doxygenconcept} fall_n::mat::FlowRule
```

```{doxygenconcept} fall_n::mat::ReturnMapping
```

## Local problems at a material point

A law whose update needs an iterative solve states it as a `PointProblem` r(x) = 0 at one
material point. The plastic consistency equation (`ConsistencyProblem`) and the finite-strain
damage update (`DamageProblem`) model it. `Newton` solves such a problem with
a linear-solve policy (`DirectSolver` by default) and a step-control policy (`FullStep` or
`Backtracking` with the Armijo test) {cite:p}`Deuflhard2011_NewtonMethods`, and returns a
`PointReport`. `local_solve_acceptable` tells whether the result may be used and
`throw_failure` reports one that may not.

```{doxygenconcept} fall_n::mat::PointProblem
```

```{doxygenstruct} fall_n::mat::Newton
:members:
```

```{doxygenstruct} fall_n::mat::PointReport
:members:
```

## Laws of concrete

`KentPark` is a uniaxial cyclic concrete law: the Kent and Park compression
envelope with confinement, linear unloading and reloading, and a linearly softening tension
branch {cite:p}`KentPark1971_FlexuralMembersConfinedConcrete,ParkPaulay1975_RCStructures`.
`KoBathe3D` is the three-dimensional plastic-fracturing law of Ko and Bathe: secant fracturing
moduli driven by the octahedral stress history, plastic flow on three surfaces and up to three
smeared cracks {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel`. Its coefficients come from
`KoBatheSpec` through `KoBatheParameters`, in MPa, and `KoBathePlaneStress` condenses out the
strain normal to the plane. `CyclicCrackBand3D` (rotating crack) and `FixedCrackBand3D` (up to
three fixed crack normals) are smeared crack-band laws regularized by a band width
{cite:p}`BazantOh1983_CrackBandConcrete,RotsBlaauwendraad1989_CrackModels`, with constants
`CrackBandParameters`. `ShearRetention` and `retention` give the fraction β of the shear
stiffness that a crack keeps {cite:p}`Walraven1981_AggregateInterlock`.

```{doxygenclass} fall_n::mat::KentPark
:members:
```

```{doxygenstruct} fall_n::mat::KentParkParameters
:members:
```

```{doxygenstruct} fall_n::mat::KentParkVariables
:members:
```

```{doxygenclass} fall_n::mat::KoBathe3D
:members:
```

```{doxygenstruct} fall_n::mat::KoBathe3DOptions
:members:
```

```{doxygenstruct} fall_n::mat::KoBatheVariables3D
```

```{doxygenstruct} fall_n::mat::KoBatheSpec
:members:
```

```{doxygenstruct} fall_n::mat::KoBatheParameters
```

```{doxygenenum} fall_n::mat::Tangent
```

```{doxygenclass} fall_n::mat::KoBathePlaneStress
```

```{doxygenclass} fall_n::mat::CyclicCrackBand3D
```

```{doxygenclass} fall_n::mat::FixedCrackBand3D
```

```{doxygenstruct} fall_n::mat::CrackBandParameters
```

```{doxygenstruct} fall_n::mat::ShearRetention
:members:
```

```{doxygenfunction} fall_n::mat::retention
```

## Laws of steel

`MenegottoPinto` is the uniaxial cyclic steel law of Menegotto and Pinto: a transition curve
between an elastic and a hardening asymptote {cite:p}`MenegottoPinto1973_SteelHysteresis`, with
the curvature degradation of Filippou, Popov and Bertero
{cite:p}`hystereticDeteriorarionRC_filippou1983`, an optional isotropic hardening and the branch
rules of OpenSees Steel02 {cite:p}`Mazzoni2006_OpenSeesManual`.

```{doxygenclass} fall_n::mat::MenegottoPinto
:members:
```

```{doxygenstruct} fall_n::mat::MenegottoPintoParameters
:members:
```

```{doxygenstruct} fall_n::mat::MenegottoPintoVariables
:members:
```

## Hyperelasticity and finite-strain damage

A `StoredEnergy` model gives W(E), S = ∂W/∂E and ℂ = ∂²W/∂E² in the Green–Lagrange strain E:
`SaintVenantKirchhoff` and the compressible `NeoHookean` {cite:p}`BonetWood2008,Holzapfel2000`.
`Hyperelastic` puts such a model behind the law interface, with the aliases
`SvkElastic` and `NeoHookeanElastic`. `FiniteStrainDamage` degrades S by g(d), with d driven
by the history of a strain-based driving force {cite:p}`JirasekBazant2002_InelasticAnalysis`,
with the aliases `NeoHookeanDamage` and `SvkDamage`. A law that reads a
`kin::Measures` directly declares `measures_type`, and `make_strain`
builds a law's strain object from one.

```{doxygenconcept} fall_n::mat::StoredEnergy
```

```{doxygenclass} fall_n::mat::SaintVenantKirchhoff
```

```{doxygenclass} fall_n::mat::NeoHookean
```

```{doxygenclass} fall_n::mat::Hyperelastic
```

```{doxygenclass} fall_n::mat::FiniteStrainDamage
```

```{doxygenfunction} fall_n::mat::make_strain
```

## Fiber sections

`SectionLayout<Space, Closure, Maps...>` is the fiber section as a material of the space of its
resultants. Each family of fibers has a map, which gives the strain of a fiber from the strain
of the section and adds its stress to the resultants, and the fibers of a family that share a
material are evaluated together over one law. With `AxialFibers` and the closure `ShearTorsion`
it is the fiber section of a beam: uniaxial laws integrated under the plane-sections
hypothesis, which gives the axial force, the bending moments and their tangent, with shear and
torsion closed by elastic rigidities
{cite:p}`Spacone1996_FibreBeamColumnModel,Li2013_FiberSectionTimoshenkoElementOpenSees`.
`SectionFiber` is one fiber, with its place, its material and its role, and `SectionPoints` holds
the sections of a host, each with the state of its fibers. `SectionSnapshot` is a read-only copy
of a section for post-processing: the elastic properties of a beam or shell section and the
state of each fiber, tagged by `FiberRole`. The builders of reinforced-concrete sections are in
{doc}`rc`.

```{doxygenclass} fall_n::mat::SectionLayout
:members:
```

```{doxygenfunction} fall_n::mat::make_section
```

```{doxygenclass} fall_n::mat::SectionPoints
:members:
```

```{doxygenstruct} fall_n::mat::SectionFiber
:members:
```

```{doxygenstruct} fall_n::mat::AxialFibers
:members:
```

```{doxygenstruct} fall_n::mat::AxialPlace
:members:
```

```{doxygenstruct} fall_n::mat::ShearTorsion
:members:
```

```{doxygenstruct} fall_n::mat::NoClosure
:members:
```

```{doxygenconcept} fall_n::mat::FiberMap
```

```{doxygenconcept} fall_n::mat::SectionClosure
```

```{doxygenstruct} fall_n::mat::SectionSnapshot
:members:
```

```{doxygenenum} fall_n::mat::FiberRole
```

## Material points and state

The state of a material point is the pair of its strain and its committed internal variables α.
A law keeps none of it. The points of one law live together in a `PointBlock`, which stores the
committed α of each point and one trial, evaluates the law and promotes the trial at the commit.
`LawMaterial` is the material of one law with the type of the law visible, and its points are a
`PointBlock`. `fall_n::Material` erases that type, and its points are a `Block`. An element or
a section holds one block for all its points and gives each one its strain. `MaterialPoint` is
one point on its own, which also stores the strain of its last commit.

```{doxygenclass} fall_n::mat::PointBlock
:members:
```

```{doxygenclass} fall_n::mat::LawMaterial
:members:
```

```{doxygenclass} fall_n::mat::Block
:members:
```

```{doxygenclass} fall_n::mat::MaterialPoint
:members:
```

A law with a crack band reads the width of the band from the host of its point as a
`BandLength`. The band sources compute it from the mesh cell of the point, each with the length
of a length unit of the mesh in the length unit of the law. A material takes one next to its
law, `Material{law, source}`. Without a source every point reads the band of the parameters of
the law.

```{doxygenstruct} fall_n::mat::BandLength
:members:
```

```{doxygenclass} fall_n::mat::LargestSideBand
:members:
```

```{doxygenclass} fall_n::mat::EquivalentSideBand
:members:
```

```{doxygenclass} fall_n::mat::AxisBand
:members:
```

A failure criterion of a point is apart from its law. A `PointCriterion` reads the strain, the
stress and the internal variables of an accepted increment and gives a demand, 1 at the limit.
`material.with(criterion)` gives the same material with the criterion at each of its points,
and the points give `demand(i)` and `demand_name(i)`, the name that the criterion declares.
`StrainLimit` measures the strain of a uniaxial point against a limit in tension and another in
compression. `Envelope` follows any criterion and keeps the largest demand that it gave, as part
of the state of the point. `solve::PointDemand` gathers the demand of the fibers or of the
points of an element.

```{doxygenconcept} fall_n::mat::PointCriterion
```

```{doxygenstruct} fall_n::mat::StrainLimit
:members:
```

```{doxygenstruct} fall_n::mat::Envelope
:members:
```

```{doxygenstruct} fall_n::mat::EnvelopeVariables
:members:
```

```{doxygenfunction} fall_n::mat::criterion_name
```

The accepted history of a set of points is a value. `points.history()` gives a `History` with the
committed variables of each point and what each of its criteria keeps, and `take_history` gives
it to these points or to others, which keep their own law, limits and host context. A `History`
is written as bytes with `write` and read with `read`, to resume a run. The variables of a law
have that form when they are `Archivable`: plain numbers, or a type that lists its fields in a
member `each_variable`. {doc}`../../adr/0029-the-history-of-points-as-a-value` gives the reasons.

```{doxygenclass} fall_n::mat::History
:members:
```

```{doxygenconcept} fall_n::mat::Archivable
```

`ProblemLaw` is a law answered by solving a local problem of another law at a continuum point,
with a solver such as `Newton`. It is a law like any other, so a material is built from it.

```{doxygenclass} fall_n::mat::ProblemLaw
:members:
```

`FieldSnapshot` is a copy of the internal fields of a material point (plastic strain, damage,
smeared cracks, fracturing history, uniaxial concrete history), returned by value through
`fall_n::Material` for export. It keeps the plastic strain as `VoigtComponents`, by value.
`FieldSink` is where the internal variables of a law write the fields that they export, each
under a name, through a function `fields(variables, sink)` next to them. A name that
`is_named_field` accepts is a field of the snapshot, and `named_record` reads the snapshot
back from a sink. Any other name is free, and `extra_fields` copies those fields. `AnyRef` carries a reference to the internal variables of a
point for state injection, and `serialize` and `deserialize` write and read one trivially
copyable state with a checked header. `CrackRecord` and `CrackReport` collect
the cracks of a local model. `sample_curve` drives an instance along a prescribed strain path
and records one `CurveSample` per strain. `uniaxial_stress` loads a 3D point in uniaxial stress
at one axial strain: it solves the five other strain components that make their stresses
vanish and returns the strain, σ_xx and the condensed tangent in a `UniaxialReport`.

```{doxygenstruct} fall_n::mat::FieldSnapshot
:members:
```

```{doxygenclass} fall_n::mat::VoigtComponents
:members:
```

```{doxygenclass} fall_n::mat::FieldSink
:members:
```

```{doxygenstruct} fall_n::mat::FieldEntry
:members:
```

```{doxygenconcept} fall_n::mat::FieldWriter
```

```{doxygenfunction} fall_n::mat::is_named_field
```

```{doxygenfunction} fall_n::mat::named_record(const FieldSink&)
```

```{doxygenfunction} fall_n::mat::extra_fields
```

`AnyRef` is a non-owning reference that carries the type of what it refers to. A point hands
its internal variables as one and takes those of another point the same way.

```{doxygenclass} fall_n::mat::AnyRef
:members:
```

```{doxygenfunction} fall_n::mat::serialize
```

```{doxygenfunction} fall_n::mat::deserialize
```

```{doxygenstruct} fall_n::mat::CrackRecord
```

```{doxygenfunction} fall_n::mat::sample_curve
```

```{doxygenfunction} fall_n::mat::uniaxial_stress
```

```{doxygenstruct} fall_n::mat::UniaxialReport
:members:
```
