# Two-scale analysis

A frame model describes each member of a structure by a beam with a section law. It cannot
follow cracking, bond and confinement inside a joint or a plastic hinge, and a continuum
model that can is too costly for a whole structure. The two-scale analysis of `fall_n::fe2`
holds both. At chosen section points of the frame, the section law comes from a continuum
model of the member region instead of a closed form. This is the FE² method of
{cite:t}`FeyelChaboche2000_FE2`, in which the macro scale drives local problems and their
homogenized response takes the place of the constitutive law
{cite:p}`Kouznetsova2001_MicroMacroHeterogeneous,Miehe2002_IncrementalVariational`. In fall_n
the macro quantities are those of a beam section. {doc}`../tutorials/two-scales` builds a
complete two-scale model step by step, and {doc}`../reference/api/fe2` lists the entities.

## The pieces

```{mermaid}
flowchart LR
    macro["macro frame model<br/>(NonlinearAnalysis or DynamicAnalysis)"]
    bridge["fe2::BeamBridge"]
    local["local model of a site<br/>(fe2::ContinuumLocal, fe2::XfemLocal, ...)"]
    macro -- "section kinematics" --> bridge
    bridge -- "downscaling: face motions" --> local
    local -- "homogenization: forces and tangent" --> bridge
    bridge -- "affine section law" --> macro
```

- The **macro model** is a frame model of beam elements, solved by `NonlinearAnalysis` or
  `DynamicAnalysis`.
- A **site** (`fe2::Site`) is one section integration point of one macro beam element,
  given by the index of the element and the index of the point.
- A **local model** represents the site. It models the concept `fe2::LocalModel`.
- `fe2::BeamBridge` reads the section kinematics of the macro beams and injects the section
  laws of the local models into their sections. `fe2::Coordinator` builds the local domains,
  one prism of hexahedra per coupled beam element with embedded longitudinal bars on
  request.
- `fe2::CoupledModel` holds the bridge and, for every site, the `Site` and its local model.
  `fe2::Analysis` owns one and drives it together with the macro solver.

The generalized strains of a section are e = (ε₀, κ_y, κ_z, γ_y, γ_z, φ′) and their
work-conjugate resultants are s = (N, M_y, M_z, V_y, V_z, T), paired as the power sᵀė. A local
model returns s, the 6 × 6 section tangent D = ∂s/∂e and the reference strain e_ref at which it
took them. The bridge injects them into the macro section as the affine law

$$
s(e) = s_\text{ref} + D\,(e - e_\text{ref}),
$$

which replaces the law of that section until the bridge clears it. The relaxation and the
safeguards described below act on this affine law, not on loose force and tangent arrays. A local
model can also hand up its moments alone, and then the macro section keeps its own law for the
axial and shear forces ({ref}`moments-alone`).

## Local models

`fe2::LocalModel` is a concept. A local model is driven by the kinematics of the two end
sections of its beam element (`drive(face_a, face_b)`), solves a step (`solve_step(time)`),
returns its section response (`response(width, height, h)`), and has the transactional
members that {doc}`state` describes: `commit`, `revert`, `finish_step`, `set_commit_rule`,
`checkpoint` and `restore`. Optional capabilities, such as the macro state of the site or a
profile of interior sections, are separate concepts that the analysis tests where it uses
them.

| Local model | What it solves |
|---|---|
| `fe2::ContinuumLocal` | a 3D reinforced-concrete prism of hexahedra, Ko–Bathe concrete {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel` and embedded Menegotto–Pinto bars {cite:p}`MenegottoPinto1973_SteelHysteresis`, with any material of the right space in their place |
| `fe2::XfemLocal` | an XFEM patch with planar cohesive cracks {cite:p}`XFEM_Original_Moes1999,Wells2001_StrongDiscontinuityCohesive`, driven by one boundary sample of the end-face kinematics |
| `fe2::AffineLocal` | the analytic law s(e) = b + D e with constant b and D, for checking the coupling algorithms against a known operator |
| `fe2::ConjugateLocal` | another local model, wrapped, with a choice of how the macro state reaches it and of where its response is read |

`fe2::ContinuumLocal` keeps its model, its materials and its PETSc solver for the life of the
object, so the crack, plastic and damage history of the concrete accumulates across macro
steps and every solve starts from the last solution. Its kinematic formulation is a template
argument, small strain by default. `fe2::ConjugateLocal` with `fe2::Station::midspan` carries
the forces and the tangent of face B to the mid-span section of a two-node span, s = Jᵀ s_B and
D = Jᵀ D_B J. With `fe2::Downscaling::dual` it controls the macro bending moment and infers the
curvature that it imposes. With `fe2::Downscaling::mixed` it controls the macro axial force and
shear forces through the translations of face B and leaves the rotations of the faces as the
macro sections give them. `fe2::LocalVariant` holds one of the continuum and XFEM models,
chosen at run time.

The tolerances of the local solves (`fe2::NewtonLimits`) have to suit the material tangent. The
concrete that the constructor of `fe2::ContinuumLocal` with f'c builds uses the secant tangent of
Ko–Bathe (`mat::Tangent::secant`), and with it the local Newton iterations converge only linearly
once a point cracks. In `examples/fe2_column` the local solves pass with `rtol` = 10⁻³ and
`max_iter` = 100. With `rtol` = 10⁻⁶ or 10⁻⁸ the cracking steps, at 0.225 to 0.25 % drift,
exhaust their sub-steps, and a cap of 50 iterations fails at 0.25 % drift. In the same example
`fe2::LocalEngine::regularized` fails at an earlier step than the SNES driver, and a block with
four cells along its axis (`LocalSpec::nz` = 4) fails at the first crack. Another material
tangent needs the constructor that takes `fe2::Materials`, with a `mat::KoBathe3D` built with
that tangent in its options. `mat::Tangent::consistent` returns the secant at a cracked point,
so in the cracking steps it converges as the secant does. Only the finite-difference tangents
differ there, and they have not been measured in that example.

## Downscaling

The local prism of `fe2::ContinuumLocal` has two end faces, face A at the start of the
element and face B at its end. Every node of a face, bar end nodes included, takes the
displacement of a rigid plane section that moves with the macro section kinematics of that
end. The interior of the prism is free. An option clamps every element level of the prism to
the macro section sampled there as well, which removes free interior modes and makes D stiffer.

The prism keeps the axes with which it was built, those of the beam in the reference
configuration. A corotational beam measures its local displacements in a frame that follows its
chord, without the rigid rotation, and `fe2::sample_section` gives them to the prism on its own
axes. The prism then works as one that turns with the beam: a rigid rotation leaves its section
forces as they are, and they are components on the current axes of the beam.

A rigid face holds the lateral expansion of the concrete next to it, and a short prism between
two rigid faces is confined over much of its length. `fe2::FaceRestraint` releases the
transverse components of the concrete face nodes along one section axis or along both. The
axial components still follow the macro section, so the face stays plane, and each released
component stays prescribed on the centroidal line where its coordinate vanishes, which holds
the translation and the twist of the face and carries its shear. The section forces and the
tangent are then those of the components left prescribed.

`fe2::BeamBridge::set_span` places the prism on the part of an element between two stations,
given as a `fe2::BlockSpan`, instead of on the whole element. A prism at the end section of an
element with several section points then has the length that the user chooses.

The kinematic transfer imposes the axial and shear deformation of the beam on the prism along
with its rotations. `fe2::Downscaling::mixed` of `fe2::ConjugateLocal` imposes the rotations
only: after each solve it compares the axial force and the two shear forces of face B with
those of the macro section and moves the three translations of face B, each by a secant on
its own force, until they agree within `fe2::MixedOptions::force_rtol`. By default that fraction
is taken of the largest of the three forces, which in a column under axial load leaves a loose
shear force. With `fe2::MixedOptions::scale_floor` below 1 it is taken of each force, or of
`scale_floor` times the largest one where the force is smaller than that. The translation found
is the start of the next step. A correction whose solve does not converge is undone and
counted, and the step keeps the last converged state with the defect it has. The axial and shear
strains of the prism are then those that its own material needs for the macro forces, and they
differ from the strains of the macro section. One-way coupling records that response and nothing
else depends on the difference. In a two-way step the macro section should take the moments of
such a prism and not its six resultants, as {ref}`moments-alone` explains.

## Homogenization

The section forces are the reactions of face B in the frame of the beam, with the moments
taken about the centroid of that face. The section tangent comes from the assembled stiffness
of the prism. With T the transfer of the six rigid motions of face B to its constrained degrees
of freedom and L the length of the prism, the static condensation onto the face motions gives

$$
D_B = L\,T^\mathsf{T} \left(K_{cc} - K_{cf}\,K_{ff}^{-1}\,K_{fc}\right) T ,
$$

taken with respect to the face-B motions per unit length with face A held fixed
{cite:p}`Kouznetsova2001_MicroMacroHeterogeneous`. `fe2::TangentMode` chooses the route:
`condensed` (finite differences when the condensation fails), `checked` (the condensed tangent
compared with an adaptive finite-difference tangent, which replaces it when they differ beyond
the tolerances) or `fd_only`. With face A at rest, the work of the face-B forces on the face
motions equals the work of the stresses in the prism, the section form of the condition of
macro-homogeneity of {cite:t}`Hill1963_ElasticPropertiesReinforcedSolids`.

```{note}
The condensed tangent is in chord coordinates, the motion of face B relative to face A over
the length of the prism. It is not the derivative of the section forces with respect to the
Timoshenko section strains. This changes the iteration path of a two-way analysis and, in the
elastic case, not the converged solution. {doc}`limitations` and the CHANGELOG list it as a
known limitation.
```

The test `fe2.consistency` checks these operations on an elastic prism of 27-node hexahedra
with Poisson's ratio zero, where uniform stretch and pure bending are exact 3D solutions that
the mesh contains.

- EA, EI_y and EI_z of the condensed tangent, mapped to section strains, agree with E A, E I_y
  and E I_z to a relative 10⁻⁸, with no coupling between the section strains.
- The shear and torsion terms lie between energy bounds, since the rigid faces restrain the
  warping.
- A two-way cantilever with one element replaced by the prism reproduces the forces and
  strains of the single-scale beam.
- The section forces satisfy the Hill–Mandel condition to a relative 10⁻⁸ over a general
  increment in chord coordinates, and the tangent stores the energy of the prism for that
  increment.

The test `fe2.tangent_length_scaling` compares the condensed tangent with finite differences
for several span lengths.

(moments-alone)=
## Moments alone

A prism that is solved at the macro axial and shear forces answers the question of which moment
goes with a curvature under those forces. `fe2::Upscaling` chooses what the macro section does with
that answer. With `section`, the default, the six resultants and the whole tangent replace the law
of the section, as written above. With `moments` the section keeps its own law for
F = (N, V_y, V_z) and takes M = (M_y, M_z, T) from the prism:

$$
\begin{aligned}
F(e) &= F_\text{law}(e), \\
M(e) &= M_\text{ref} + S\,(e_M - e_{M,\text{ref}}) + C\,\bigl(F_\text{law}(e) - F_\text{ref}\bigr),
\end{aligned}
\qquad
S = D_{MM} - D_{MF}\,D_{FF}^{-1}\,D_{FM}, \quad C = D_{MF}\,D_{FF}^{-1} .
$$

This is the affine law of the prism with its axial and shear strains solved for the forces that the
macro section carries. Those strains do not enter, so the two scales may disagree on them. S and C
are also the same whether the prism measures them along the chord or on the section. The beam
assembles the exact derivative of this response, which is not symmetric in general.

```cpp
fe2::ConjugateLocal local{std::move(prism),
                          {.downscaling = fe2::Downscaling::mixed,
                           .upscaling = fe2::Upscaling::moments,
                           .station = fe2::Station::midspan,
                           .width = 0.30,
                           .height = 0.50,
                           .mixed = {.axial_stiffness = EA, .shear_stiffness = GA}}};
```

- `moments` needs `Downscaling::mixed`, and the constructor refuses it with the other operators.
  They impose the axial and shear strains, so the forces of the two scales differ at the solution
  and the moment handed up would depend on the tangent.
- When the prism carries the macro forces exactly, F_law(e) = F_ref at the solution and the term in
  C vanishes. What the prism leaves of them, up to `fe2::MixedOptions::force_rtol`, reaches the
  moments through C.
- The axial and shear response of the macro section stays that of its own law. A softening of the
  prism in shear or a loss of its axial stiffness does not reach the frame.
- A prism that has cracked through can lose the stiffness in D_FF. The library takes its symmetric
  part, scales it by the stiffnesses of the undamaged section and raises its eigenvalues to 10⁻³
  before it inverts it, which bounds C.
- A local model of the user hands up its moments by setting `SectionResponse::upscaling`. A beam of
  the user takes them when it models `fe2::LawSharing`, as the beams of the library do.

The test `fe2.moment_feedback` puts a local law with coupled forces and moments under a cantilever,
whose section forces are known from statics. The station takes the curvature that the local law
needs for its moment, and the axial and shear strains of the macro section.

## Coupling modes

`fe2::AnalysisOptions::coupling` selects the mode, a `fe2::Coupling`.

| Mode | One macro step |
|---|---|
| `one_way` | the macro step runs with its own section law (any injected law is cleared), then every local model follows the macro kinematics; nothing returns to the macro model |
| `lagged` | one macro solve with the laws of the previous step, then every local model, whose responses become the laws of the next step |
| `two_way` (the default) | a staggered fixed-point iteration between the macro step and the local solves inside the step, until the coupling test passes or the iteration cap is reached |

The steps before `AnalysisOptions::start_step` run the macro solver alone.
`fe2::Analysis::initialize()` solves every local model once at the current macro state, before
the first coupled step, and by default keeps the responses as the predictor of the first
two-way step.

Two choices differ from the method of {cite:t}`FeyelChaboche2000_FE2`. The local model is a
region of the size of the member driven by the kinematics of the beam, not a representative
volume driven by the strain of one material point. The two scales are coupled by a staggered
fixed point over whole macro steps, not by a local solve inside every macro Newton iteration.

## The staggered iteration

A two-way step stores checkpoints of the macro solver and of every local model, fixes the
target of the step and runs iterations k = 0, 1, … up to `AnalysisOptions::max_iter` (4 by
default, and a cap below 2 is raised to 2). The step ends at its first accepted iterate, which
can be that of iteration 0. The predictor P of iteration 0 is the last accepted feedback, and
that of iteration k > 0 is the iterate of iteration k − 1. One iteration

1. solves the macro step from its checkpoint with P injected, with the macro cutback and the
   backtracking of P when they are on and the solve fails;
2. restores each local model to its checkpoint, drives it with the macro kinematics and solves
   it, starting where `AnalysisOptions::exchange_start` says;
3. relaxes each fresh response against P and passes it through the optional adaptive
   relaxation, tangent regularization, jump limiter and gap limiter;
4. measures, per site, the force residual between the macro section forces and the processed
   response, and the tangent residual between the processed tangent and that of P.

The iterate is accepted when the largest residuals over the sites are within
`fe2::Tolerances`: 0.05 for the force and for the tangent by default, with optional separate
bounds for the largest component and the largest column. The residuals are scaled relative
gaps whose norm `fe2::Norm` chooses. An accepted step lets the macro solver commit and the local
models close their step.

A gap is divided by the larger of the two quantities that it compares, and by no less than
`Tolerances::force_scale` for the forces or `Tolerances::tangent_scale` for the tangents. Both are 1
by default, in the units of the program, which means 1 kN in a model in kN and 1000 kN in a model
in MN. In MN a section with a shear force of 0.030 against 0.025 in its local model has a residual
of 0.005, which a tolerance of 0.05 accepts although the two differ by a sixth. The same model in kN
has a residual of 0.17 and does not close. Give `force_scale` a force that is small for the section,
such as one hundredth of its axial load, and the verdict no longer depends on the units:

```cpp
.rtol = {.force = 0.05, .tangent = 0.05, .force_scale = 0.006}   // MN, a column under 0.6 MN
```

The jump limiter, the gap limiter and the recovery measure with the same scales.

Each of these iterations is an exchange between the scales. In every one the material of a local
model evolves from the start of the step, and `fe2::ExchangeStart` chooses where the Newton
iterations begin. `step_start`, the default, begins at the solution of the start of the step.
`last_exchange` begins at the solution that the local model reached in the exchange before, which
is close when the macro step moved little. A solve that does not converge from there starts over
from the start of the step, so the choice does not make a step fail, and the first exchange of
every step begins at the start of the step. The fixed point is the same with both, up to the
tolerances of the local solves. A tolerance relative to the initial residual asks for more with
`last_exchange`, because that residual is smaller, and `fe2::NewtonLimits::atol` bounds it. The
local solves of `examples/fe2_column` add up to 1065 iterations with `step_start` and to 899 with
`last_exchange`. With an absolute tolerance in its place (`rtol` = 10⁻¹² and `atol` = 10⁻⁴ MN),
which asks the same of both, they add up to 983 and 607. A local model of the user takes part by
offering `guess()` and `set_guess(guess)`, the concept `fe2::GuessKeeping`.

The residuals are measured after relaxation. With a relaxation factor ω < 1 the test sees about
ω times the defect of the unrelaxed fixed point and accepts defects up to the tolerance over ω.
Without a predictor, in the first iteration of the first coupled step, only the force
residuals are tested.

When no iterate is accepted, `fe2::Recovery::mode` decides, a `fe2::Regime`.

- `strict` (the default) restores both scales and reports the step as failed.
- `hybrid` restarts the step and advances the macro model with the last accepted feedback
  injected. No iterate met the exchange tolerance, and the step is reported with
  `converged = true`, `regime = Regime::hybrid` and `stop_reason = StopReason::hybrid_done`.
- `one_way` runs two-way steps as one-way steps.

Only `regime = Regime::strict` with `stop_reason = StopReason::converged` in
`fe2::CouplingReport` means that the tolerances accepted the exchange. The example
`fe2_cantilever` builds both scales of an elastic cantilever and runs them one-way and two-way:

```{literalinclude} ../../examples/fe2_cantilever/main.cpp
:language: cpp
:start-at: // Each site couples the section point of its element
:end-before: const std::array<double, 3> reference{E * A, E * Iy, E * Iz};
:dedent: 4
```

It checks EA, EI_y and EI_z of the homogenized tangent against E A, E I_y and E I_z (1 %, 2 %,
2 %), the forces of each local model against the macro section forces at its site (1 %), and
the two-way tip deflections against the Timoshenko cantilever P L³/(3 E I) + P L/(κ G A) (2 %).

## Relaxation

`AnalysisOptions::relaxation` holds a `fe2::Relaxation`, one of three parameter types.
With u_k the response injected into the macro solve of iteration k, ũ the fresh local response
and r_k = ũ − u_k, the relaxed response is u_{k+1} = u_k + ω r_k, applied to the forces and the
tangent {cite:p}`KuttlerWall2008_FixedPointFSI`.

| Type | Factor ω |
|---|---|
| `fe2::NoRelaxation` (the default) | 1, the fresh response unchanged |
| `fe2::FixedRelaxation` | constant, 0.7 by default |
| `fe2::Aitken` | dynamic, 0.5 in the first two iterations of a step, then the Aitken update clamped to [0.05, 1] by default |

The Aitken update of {cite:t}`KuttlerWall2008_FixedPointFSI` reads

$$
\omega_k = -\,\omega_{k-1}\,
\frac{r_{k-1}^\mathsf{T}\,(r_k - r_{k-1})}{\lVert r_k - r_{k-1} \rVert^2},
$$

with r the difference of the six section forces between the fresh response and the predictor,
both evaluated at the reference strain of the fresh response. It damps the period-2
oscillation between iterations that a constant factor can sustain in heavily cracked states.
The factor comes from the forces only and is applied to forces and tangent alike. Every site
relaxes with its own instance, so the history of one site does not mix with another.

## Tangent regularization

A cracked local model can return a tangent that is singular or indefinite, which the macro
Newton iteration cannot use. `fe2::Regularization::mode`, a `fe2::Regularizer`, modifies the
tangent of every two-way iterate and keeps its forces.

| Mode | Effect |
|---|---|
| `none` (the default) | no change |
| `blend` | D ← α D + (1 − α) D_P with the tangent D_P of the predictor, α = 0.35 by default |
| `spectral_floor` | floors the eigenvalues of the symmetric part of the scaled tangent |
| `blend_spectral` | `blend`, then `spectral_floor` |
| `secant_column` | replaces each invalid or too soft column by a diagonal column built from the stiffness scale, the previous tangents and the secant s_j/e_j |

The floors act on a scaled tangent, so they do not depend on the units. With d_i = |D_ii| taken
at the first regularization of the site and Λ = diag(d), the scaled tangent
D̃ = Λ^{−1/2} D Λ^{−1/2} has no units. Its symmetric part has eigenvalues λ_k. With
s = max(max_k |λ_k|, ‖D̃‖_F / 6, 1), r_n = `negative_floor` (0.25 by default) and
r_p = `positive_floor` (0.02 by default), an eigenvalue below −r_n s rises to −r_n s, and an
eigenvalue in [−64 ε s, r_p s) rises to r_p s, with ε the machine epsilon. The band of 64 ε s
counts an eigenvalue within a few rounding units of zero as zero whatever its sign. The skew
part of D is kept {cite:p}`GolubVanLoan2013_MatrixComputations`. The test `fe2.tangent_floor`
checks that the floor gives the same result in any work-conjugate unit system and floors a
softening component against its own stiffness.

## Executors

The local solves of one pass run through an executor. `fe2::SerialExecutor`, the default, runs
the sites in order on the calling thread. `fe2::OpenMPExecutor` runs them across an OpenMP team.
PETSc is built without thread safety, and concurrent local solves that build PETSc objects
race inside it. `fe2::Analysis` therefore rejects `OpenMPExecutor` at compile time unless the
trait `fe2::thread_safe_local` is true for its local model type. `fe2::AffineLocal` declares
it, and the local models that build PETSc objects keep it false. The compile check
`fe2.openmp_local` covers the rejection, and the test `fe2.affine_local` checks that the OpenMP
executor reproduces the serial coupled steps. One thread at a time reads the macro model, so
only the local models run concurrently. The seed cache evicts the same seeds as in a serial
run, which the test `fe2.runtime` checks.

`fe2::RankExecutor` divides the sites among the MPI ranks of a communicator
({doc}`../guides/ranks`). A rank solves the local models of its sites, and after each pass the
ranks exchange the section laws. By default every rank repeats the whole macro model, so the run
gives the bits of one rank, which the test `fe2.ranks` checks. The macro model may be divided
too. A seed cache with a capacity counts the seeds of each rank.

## History transfer

`fe2::history` carries material history between the scales. A `fe2::history::Sample` records
one state of a material point: a measure, its work conjugate and, optionally, the serialized
internal state of its law. The pair follows the measure, (ε, σ) for a uniaxial law, (e, s) for a
section, Voigt strain and stress for a continuum point, opening and traction for a crack, so
that the conjugate times the increment of the measure is a work density, as in
{cite:t}`Hill1963_ElasticPropertiesReinforcedSolids`. A `fe2::history::Ledger` holds the samples
carried from a source model to a target model, with a direction (macro to local, local to
macro, or both for a comparison) and a seeding rule (none, the last accepted state, a full
replay, or the last accepted state followed by the current increment). `fe2::history::compare`
measures the work gap between two histories of the same points, and
`fe2::history::is_compatible` says which roles of points may exchange history. The test
`fe2.history_transfer` restores the committed state of a macro steel fiber into a local bar and
checks that it continues the branch of the macro fiber.

## Activation of local models

Not every site needs its local solve at every step. With an `fe2::ActivationRule` in
`fe2::RuntimeOptions::activation` the runtime computes for each site a metric from the norm of
the macro strain, its change since the last accepted state, the norm of the macro section forces
and the degradation of the last accepted response, each over its threshold. The site is solved
when the metric reaches 1. By default a site that has been activated stays active. A site that
is not solved receives its last accepted response, moved to the current macro state, by default,
or a response with zero forces and a zero tangent while it has none or when
`ActivationRule::skipped` asks for it. With the `fe2::SeedCache` of `RuntimeOptions::seeds`, on by
default, the runtime also keeps a seed checkpoint of the last accepted state of every site. The test `fe2.runtime` checks that adaptive activation
skips low-demand sites and that seed reuse restores the last accepted local checkpoint.

A separate gate decides whether a site may switch to an XFEM local model. `fe2::can_enrich`
passes when the local model kind is enrichable, the macro step has reached
`fe2::EnrichmentOptions::first_step` (10 by default), the damage of the site reaches
`min_damage` (0.20) and its principal strain reaches `min_strain` (2.5 × 10⁻³). These defaults
are screening values, not calibrated parameters. The caller supplies the damage and the
strain of the site.
