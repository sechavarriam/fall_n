# Add a material

A constitutive law in fall_n is a plain class. It models the concepts of
`include/fall_n/mat/Law.hh`, and `fall_n::Material` wraps it for the elements. The law derives
from no base class and overrides no virtual function {cite:p}`Cleeland1997_ExternalPolymorphism`.
This guide lists what a law provides, how it becomes a material, the state rules it follows,
the tests it passes and the files that a contribution touches. {doc}`../explanation/materials`
describes the laws of the library, and {doc}`../reference/api/mat` documents every member.

## Strain, stress and space

A law pairs a strain measure ε with its work-conjugate stress σ {cite:p}`BonetWood2008`. The
concepts `fall_n::mat::KinematicMeasure` and `mat::ConjugateStress` describe the two types. Each
has a compile-time `num_components`, read access `k[i]`, `components()`, a default constructor
and copies, and the strain also declares its dimension `dim`. `mat::ConjugatePair` requires the same number of components on both sides, so the
tangent D = ∂σ/∂ε is square.

A constitutive space is a tag type that names one such pair. `include/fall_n/mat/spaces.hh`
defines these spaces.

| Space | `strain_type` and `stress_type` | Components |
|---|---|---|
| `mat::Uniaxial` | `Strain<1>`, `Stress<1>` | ε_xx |
| `mat::Plane2D` | `Strain<3>`, `Stress<3>` | xx, yy, xy |
| `mat::Solid3D` | `Strain<6>`, `Stress<6>` | xx, yy, zz, yz, xz, xy |
| `mat::Timoshenko3D` | `BeamStrain<6, 3>`, `BeamResultants<6>` | ε, κ_y, κ_z, γ_y, γ_z, θ′ |
| `mat::Timoshenko2D` | `BeamStrain<3, 2>`, `BeamResultants<3>` | ε, κ, γ |
| `mat::EulerBernoulli2D` | `BeamStrain<2, 2>`, `BeamResultants<2>` | ε, κ |
| `mat::Shell3D` | `ShellStrain<8, 3>`, `ShellResultants<8>` | membrane strains, curvatures, transverse shear strains |

The continuum strains store the engineering shear γ_ij = 2ε_ij in Voigt order
{cite:p}`Belytschko2014_NonlinearFEM`. `mat::Plane2D` leaves the choice between plane stress and
plane strain to the law.

## The law concepts

Each tier adds members to the one before it. All the concepts live in `fall_n::mat`.

| Concept | What the law provides | Laws of the library that model it |
|---|---|---|
| `mat::Law` | `strain_type`, `stress_type` and `tangent_type`, and on a const law `stress(k)`, which returns σ(k), and `tangent(k)`, which returns D(k) | every law |
| `mat::LinearLaw` | `tangent()` without argument, the constant D | `mat::LinearElastic3D`, `mat::ElasticSection3D` |
| `mat::InelasticLaw` | `state_type` for the internal variables α, `commit(k)` and `state()` | `mat::MenegottoPinto`, `mat::KentPark`, `mat::KoBathe3D`, `mat::FiberSection3D` |
| `mat::DrivenLaw` | on a const law, `stress(k, α)`, `tangent(k, α)` and `commit(α, k)` with an α kept outside the law | `mat::MenegottoPinto`, `mat::KentPark`, `mat::KoBathe3D` |
| `mat::InjectableLaw` | `set_state(α)`, which replaces α | `mat::MenegottoPinto`, `mat::KoBathe3D` |

Other concepts name optional members. `mat::ShareableLaw` holds for a law that one object can
serve to several material points, either a driven law or a law without `commit(k)`.
`mat::InitialTangentLaw` holds for a law with `initial_tangent()`, the tangent D₀ of the
virgin point. `mat::Stateful` and `mat::Committing` name `state()` and `commit(k)` on a law or
an instance.

Two members lie outside the concepts and are still needed. `space_type` names the space.
`mat::Instance` and the deduction guide of `Material` read it, so a law without it cannot become
a material. `parameters_type`, when the law declares it, lets `mat::Instance` build the law from
its parameter structure alone. The vocabulary of {doc}`../dev/style` applies to these structures.
Physical input and constants are a `Spec` or `Parameters`, and numerical knobs are `Options`.

The Menegotto–Pinto steel law {cite:p}`MenegottoPinto1973_SteelHysteresis` is a compact example
of a driven law. Its type members come first.

```{literalinclude} ../../include/fall_n/mat/MenegottoPinto.hh
:language: cpp
:start-at: class MenegottoPinto {
:end-before: /// Number of strain components, one.
```

The driven overloads read and advance an α that the caller owns.

```{literalinclude} ../../include/fall_n/mat/MenegottoPinto.hh
:language: cpp
:start-at: /// Stress at a trial strain from a committed state, which is not changed.
:end-before: /// Stress at a trial strain from the law's own committed state.
:dedent: 4
```

The law also keeps an α of its own for the overloads without a state argument, which makes it
an `InelasticLaw` and an `InjectableLaw` as well. The header ends with one assertion per
concept, so that a member renamed later fails to compile in the header of the law and not in an
element.

```{literalinclude} ../../include/fall_n/mat/MenegottoPinto.hh
:language: cpp
:start-at: static_assert(Law<MenegottoPinto>
:end-at: static_assert(InjectableLaw<MenegottoPinto>
```

## From a law to a material

`fall_n::Material<Space>` owns one `mat::Instance` and one stress update behind a virtual
interface {cite:p}`Iglberger2023_DesignPrinciplesCpp`. The instance holds the law, the stored
strain and, for a driven law, α. The stress update decides how the stress, the tangent, the
commit and the revert reach the law.

Built from a law alone, `Material{law}` deduces its space from `space_type` and chooses the
update by the tier of the law. An `InelasticLaw` gets `mat::InelasticUpdate`, and any other law
gets `mat::ElasticUpdate`. The test `api.deduction` checks the deduced types.

```{literalinclude} ../../tests/api/deduction.cpp
:language: cpp
:start-at: /// Type that Material{L} deduces.
:end-before: /// True when Material{args...} deduces a class template argument and constructs.
```

The constructor with two arguments takes an instance and an update. It selects another strain
storage (`mat::LastStrain` by default, `mat::HistoryState`, `mat::StrainRing` or
`mat::TrialStrain`) or another update.

| Update | Stress and tangent | Commit | Revert |
|---|---|---|---|
| `mat::ElasticUpdate` | call the law | changes nothing | does nothing |
| `mat::InelasticUpdate` | call the law with the committed α | advances α through the law and stores the strain | calls `law.revert(α)` when the law defines it and drops a pending trial strain |
| `mat::ProblemUpdate` | solve a local nonlinear problem from the committed α at a continuum point, and call the law on a strain | at a continuum point, solve from the committed α and store the result | as `mat::InelasticUpdate` |

`mat::ProblemUpdate` raises `fall_n::DomainError` when its local solve ends without an
acceptable solution, so that the global solver cuts the step.

A law that needs the whole continuum kinematics, and not only the Voigt strain, adds overloads
on `kin::Measures<dim>`. A law with its own α provides `stress(kin)` and `tangent(kin)`. A
driven law provides `stress(kin, α)`, `tangent(kin, α)` and `commit(α, kin)` together. A partial
set fails to compile with a static assertion, which the compile checks
`mat.rejects_measures_plain` and `mat.rejects_measures_driven` verify. Any other law receives
the strain that `make_strain` extracts from the kinematics.

## State rules

A law follows the commit discipline of return mapping
{cite:p}`SimoHughes1998_ComputationalInelasticity`, which {doc}`../explanation/state` and
{doc}`../adr/0003-state-discipline` describe for the whole library.

- `stress` and `tangent` are const. They read the committed α and never change it, whatever
  trial strain they receive.
- `commit(k)` accepts a converged strain and advances α from its committed value. It is the
  only call that changes α. For a driven law the instance owns α and passes it in, and any other
  inelastic law keeps α inside itself.
- `revert()` discards what was not committed. Evaluation never changes α, so a law needs no
  revert member. `mat::InelasticUpdate` calls `law.revert(α)` only when a driven law defines it.
- A committed step is undone by a copy and not by `revert()`. `Model::checkpoint` copies the
  elements with their materials, and copying a `Material` deep-copies its instance and its law.

The test `mat.state` checks the first and the last rule on the inelastic laws of the library.
After a committed history it evaluates a trial strain A, an unrelated strain B and A again, and
requires the same stress and tangent bit for bit. It then checks that `revert()` and the
restoration of a copy return the response at A bit for bit.

**Sharing.** The constructor of `mat::Instance` from a `std::shared_ptr` exists only for a
`ShareableLaw`, because a commit at one point must not change the response at another. Copying
an instance deep-copies its law, so copies never share it by accident.

**Virgin tangent.** `mat::initial_tangent(law)` returns D₀. It calls `initial_tangent()` when
the law has it, evaluates the tangent at zero strain with a value-initialized α for a driven law,
and evaluates it at zero strain for any other law. A law that keeps α inside itself and is not
driven must define `initial_tangent()`, which a static assertion checks (compile check
`mat.rejects_initial_tangent`). `Material::tangent()` without argument returns D₀, and the
elements assemble their linear stiffness K_0 from it. A value-initialized `state_type` is
therefore the virgin state of the law.

**State injection.** Two-scale analysis transfers the history of a point with
`Material::set_state(mat::StateRef::from(α))`, which calls `mat::Instance::set_state(α)`. The
instance keeps α itself when the law is driven, so every driven law accepts an injected state,
and it calls `set_state(α)` of a law that keeps α inside itself. `Instance::law()` is read-only,
so this is the one way to replace α. `can_set_state()` tells whether the instance has
`set_state`, and without it `set_state` throws `fall_n::Error` of kind `unsupported`. `StateRef::as<T>()` accepts only the exact type it was built from and throws
`fall_n::Error` of kind `usage` on any other. The test `mat.state_injection` drives this path.

```{literalinclude} ../../tests/mat/state_injection.cpp
:language: cpp
:start-at: TEST_CASE("a copy of the variables of a point is injected into another point")
:end-before: TEST_CASE("a point refuses variables that are not those of its law")
```

**Output.** A state that has fields to write declares a free function
`fields(const State&, mat::FieldSnapshot&)` next to its definition, and `Material::field_snapshot`
finds it by argument-dependent lookup. The header asserts `mat::FieldSource<State>`, so a renamed
member is a compile error instead of a field that disappears from the output. The Kent–Park
law writes its branch and history points this way.

```{literalinclude} ../../include/fall_n/mat/KentPark.hh
:language: cpp
:start-at: /// Writes the branch and the history points of a KentParkState into an output snapshot.
:end-at: static_assert(FieldSource<KentParkState>);
```

## The tangent test

A Newton solve converges quadratically only with the tangent that is consistent with the stress
update of the law {cite:p}`SimoTaylor1985_ConsistentTangent`. The test `mat.tangents`
(`tests/mat/tangents.cpp`) compares the tangent of each law with a central difference of its
own stress response, and every law declares one class.

```{literalinclude} ../../tests/mat/tangents.cpp
:language: cpp
:start-at: // Compares the tangent of each constitutive law of mat with a central difference of
:end-at: // difference straddles two branches.
```

The case of the Menegotto–Pinto law commits a history, evaluates a trial strain on each branch
and requires the exact class.

```{literalinclude} ../../tests/mat/tangents.cpp
:language: cpp
:start-at: TEST_CASE("Menegotto-Pinto tangent is exact on every branch")
:end-before: TEST_CASE("Kent-Park tangent is exact on its smooth branches")
```

A law that you add gets a case of its own in this file, with its declared class and trial
strains away from the kinks of the law.

## Steps

1. **Header.** Write `include/fall_n/mat/<Name>.hh`, named after its main type. It starts with
   the two SPDX lines, `#pragma once` and a `/// \file` paragraph of at most six lines that
   names the types and the bibliography keys it implements. The law lives in `fall_n::mat`,
   declares `space_type`, documents every public member and asserts the concepts it models.
   Doxygen fails the documentation job on an undocumented public entity.
2. **Umbrella.** `tools/umbrellas.py --write` adds the header to `include/fall_n/mat.hh` in
   dependency order, and the CI runs `tools/umbrellas.py --check`.
3. **Tests.** Add a case to `tests/mat/tangents.cpp` and, for an inelastic law, a subcase to the
   first test of `tests/mat/state.cpp`. Tests of the response itself go in
   `tests/mat/<topic>.cpp`, registered in `tests/CMakeLists.txt` with
   `fall_n_test(mat <topic> LIBS EIGEN LABEL unit)`, which gives the CTest name `mat.<topic>`
   and the target `test_mat_<topic>`. A combination that the law rejects at compile time gets a
   source under `tests/mat/rejects/` registered with `fall_n_compile_fail`.
   {doc}`../reference/tests` lists the suite.
4. **Names and comments.** Follow {doc}`../dev/style` and run its checkers, which the CI runs
   with `--strict`.
5. **Changelog.** Add an entry under "Added" in `CHANGELOG.md`.

The commands below, run from the root of the repository, cover steps 2 to 4 with the `release`
preset of {doc}`install`.

```powershell
py -3.12 tools/umbrellas.py --write
py -3.12 tools/naming/check.py --paths include tests examples --strict
py -3.12 tools/lint/comments.py --paths include tests examples --strict
py -3.12 tools/naming/check_layers.py --strict
cmake --build build-release --target test_mat_tangents test_mat_state
ctest --test-dir build-release -R '^mat\.(tangents|state)$' --output-on-failure
```
