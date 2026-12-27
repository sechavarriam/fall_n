# Migrate materials from 0.1 to 0.2

Version 0.2 changes how a constitutive law is written and how it is hosted. The state of a
material point is the pair of its strain and its internal variables α, and the word state
names only that pair. A law keeps none of it,
`fall_n::Material` is the law, and the points that a material makes keep the state. The release
has no compatibility aliases for the names of 0.1. A program or a law written for 0.1 is ported
with the two tables below, and {doc}`add-material` describes the form that a law has now.

## A program that builds models

A model is built as before: `Material{law}` deduces its space and `Model{domain, material}`
takes it. What changes is the code that drove a `Material` as if it were one point.

| 0.1 | 0.2 |
|---|---|
| `Material<S> point{law};` then `point.stress(k)`, `point.commit(k)` | `auto point = Material{law}.point();` with the same verbs |
| `material.tangent()` without a strain | `material.initial_tangent()`, also on a point |
| `material.state()` | `point.variables()` |
| `set_state(ref)`, `can_set_state()` | `set_variables(ref)`, `takes_variables()` on a point |
| `field_snapshot()` | `named_fields()` on a point |
| `Material{instance, update}` | `Material{law}`. A law answered by a local problem is `Material{mat::ProblemLaw<Law, Problem>{law}}` |
| `mat::Instance<Law, Storage>` and its aliases, such as `mat::ElasticMaterial3D` | removed. `mat::LawMaterial<Law>` is the material with the type of its law visible |
| `mat::ElasticUpdate`, `mat::InelasticUpdate`, `mat::ProblemUpdate` | removed |
| `fall_n::MaterialRef`, `fall_n::MaterialConstRef` | removed |
| `mat::StateRef` | `mat::AnyRef`, the type that the alias named |
| `xfem::CohesiveCrackState`, `xfem::SlipState`, the member `state` of their responses | `xfem::CohesiveCrackVariables`, `xfem::SlipVariables`, the member `variables` |
| `xfem::advance_cohesive_state` | `xfem::next_cohesive_variables` |
| `mat::LastStrain`, `mat::TrialStrain`, `mat::StrainRing`, `mat::HistoryState` | removed. A point of an element stores no strain |
| `mat::FiberSection3D{closure, fibers}` | `mat::make_section<mat::Timoshenko3D>(closure, fibers)`, a `mat::SectionLayout` |
| `mat::Fiber`, `mat::FiberPosition{y, z}` | `mat::SectionFiber<mat::AxialFibers>` with `place`, `material` and `role` |
| `rc::make_fibers(spec, factory, factory, factory)` | `rc::make_fibers(spec, cover, core, steel)`, three materials |
| `element.material_points()`, a vector of owning points | `element.material_points(u_local)`, a range of views, and `element.points()`, the whole set |
| `element.set_state(ref)`, `element.can_set_state()` | `element.set_variables(ref)`, `element.takes_variables()` |
| `solve::FirstNonlinearity{{.cracking, .yield, .compression}}` given to `pause_on_damage`, `io::DamageTracker` or `io::FiberRecorder` | `rc::make_section(spec, rc::OnsetStrains{.cracking, .yield, .compression})` for the sections, and `solve::PointDemand{}` for the analysis |
| `solve::MaxStrain{eps_ref}` | `material.with(mat::StrainLimit{.tension = eps_ref, .compression = eps_ref})` on each material of the section, and `solve::PointDemand{}` |
| `solve::OnsetStrains` | `rc::OnsetStrains` |
| `tracker.current_ranking()`, `tracker.peak_ranking()` | `tracker.ranking()`. For the largest demand of the run, the materials carry `mat::Envelope{criterion}` |
| `tracker.criterion()` | The criterion that the program gave to the tracker, kept by the program |
| `model.update_strains()`, `element.update_strains()`, the concept `elem::StrainUpdating` | removed. No pass recomputes strains: the points of an element store none, and a reader asks for them at a displacement, `element.material_points(u_local)` |
| `mat::KentParkState`, `mat::MenegottoPintoState`, `mat::PlasticState`, `mat::J2State`, `mat::DamageState` | `mat::KentParkVariables`, `mat::MenegottoPintoVariables`, `mat::PlasticVariables`, `mat::J2Variables`, `mat::DamageVariables` |
| `mat::KoBatheState3D`, `mat::KoBatheState`, `mat::CyclicCrackBandState`, `mat::FixedCrackBandState`, `mat::IsotropicHardeningState` | `mat::KoBatheVariables3D`, `mat::KoBatheVariables`, `mat::CyclicCrackBandVariables`, `mat::FixedCrackBandVariables`, `mat::IsotropicVariables` |

Two materials are the same material when one is a copy of the other. The fibers of a section
that received the same material are evaluated together, so a section is built from one material
per kind of fiber and not from one material per fiber.

## A law

A law of 0.1 offered `stress(k, α)`, `tangent(k, α)` and `commit(α, k)`, and kept an α of its
own for the overloads without it. A law of 0.2 offers `respond(in, out)` and keeps nothing.

| 0.1 | 0.2 |
|---|---|
| `state_type` | `variables_type` |
| `stress(k, α)`, `tangent(k, α)`, `commit(α, k)` | `respond(in, out)`, which reads `in.strain` and `in.variables` and writes `out.stress`, `out.variables` and, when `out.tangent` is not null, `*out.tangent` |
| `stress(k)`, `tangent(k)`, `commit(k)`, `state()`, `set_state(α)` on the law's own α | removed. The points keep α |
| overloads on `kin::Measures` | `measures_type`, and `in.measures`, a pointer that is null at a strain alone |
| `initial_tangent()` | removed. D₀ is the tangent of `respond` at zero strain from value-initialized variables |
| `law.set_tangent_mode(mode)` of the Ko–Bathe laws | removed. The tangent is the member `tangent` of `mat::KoBathe3DOptions`, given to the constructor: `KoBathe3D{fc, {.tangent = mode}}`. The plane law starts from `KoBathe3DOptions::paper()` |
| `mat::Law`, `mat::LinearLaw`, `mat::InelasticLaw`, `mat::DrivenLaw`, `mat::InjectableLaw`, `mat::ShareableLaw` | `mat::ConstitutiveLaw`, and `mat::LinearizableLaw` for a law with `linearize` |
| `mat::DeformationLaw`, `mat::DrivenDeformationLaw` | removed. The law declares `measures_type` |
| `<fall_n/mat/Law.hh>` | `<fall_n/mat/ConstitutiveLaw.hh>`, and `<fall_n/mat/ConjugatePair.hh>` for the concepts of a strain and its stress |
| `<fall_n/mat/DeformationLaw.hh>` | `<fall_n/mat/make_strain.hh>` |

The body of `respond` is the body of the old `stress(k, α)` followed by that of `commit(α, k)`
on `out.variables`, which starts as a copy of `in.variables`. A law that solved its local
problem twice, once in `stress` and once in `commit`, now solves it once. `mat::check_law`
verifies the rules that the compiler cannot check, on a strain path of your own.

## Behavior to check

On the reference toolchain the stresses, the tangents and the internal variables of every law
of the library have the bits of 0.1. Two readings changed, and one output gained rows.

- `strain()` of a point returns the strain of its last `commit` or `set_strain` for every law.
  In 0.1 a law without internal variables kept the strain of the last `set_strain`.
- A fiber section keeps no report of its last evaluation. `mat::SectionReport` is removed, and
  the state of a section is read fiber by fiber.
- A fiber section evaluates the fibers of one material together, and two fibers are of one
  material when they received the same material object or a copy of it. A section whose
  fibers each get a material object of their own is still right, bit for bit, and is
  evaluated fiber by fiber: on the 92 fibers of the reference column its commit of a strain
  that was not evaluated before takes about 1.6 times as long as in 0.1. Build one
  material per kind of fiber and give it to all of them, as `rc::make_fibers` does.
- The readers of material points see the bars. `Model::snapshot`, `Element::point_snapshots`,
  `fe2::ContinuumLocal::point_snapshots()` and `io::vtk::write_point_fields` include the
  points of an `elem::Truss`, with the axial strain and stress in the first component, so
  the files and the snapshots of a model with bars gain those points. The averages of the
  report of a continuum local model still count its concrete alone.
