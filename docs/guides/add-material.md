# Add a material

A constitutive law in fall_n is a plain class. It models the concept
`fall_n::mat::ConstitutiveLaw` of `include/fall_n/mat/ConstitutiveLaw.hh`, and
`fall_n::Material` wraps it for the elements. The law derives from no base class and overrides
no virtual function {cite:p}`Cleeland1997_ExternalPolymorphism`. This guide lists what a law
provides, how it becomes a material, the state rules it follows, the tests it passes and the
files that a contribution touches. {doc}`../explanation/materials`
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

## The law concept

A law is a functional. From a strain K and the committed internal variables αₙ of a point it
gives the stress T, the variables αₙ₊₁ after the increment and, when asked, the tangent
D = ∂T/∂K. The law itself keeps no state: the points of a material keep αₙ, and one law object
serves all of them. `mat::ConstitutiveLaw` asks for one type and one member.

| Member | What it is | When the law declares it |
|---|---|---|
| `space_type` | the constitutive space | always |
| `respond(in, out) const` | the response, of type `mat::LawStatus` | always |
| `variables_type` | the internal variables α | a law with memory |
| `trial_data_type` | what a trial keeps for `linearize` | a law that reuses its evaluation |
| `measures_type` | the kinematic carrier, `kin::Measures<dim>` | a law that reads it besides the strain |
| `host_context_type` | what the law reads from the host of the point | a law that needs it, such as a band width |
| `linearize(in, trial, D) const` | the tangent of a trial that `respond` solved | a `mat::LinearizableLaw` |

`mat::LawInput<Law>` carries `strain`, `variables`, `host_context` and `measures`, and
`mat::LawOutput<Law>` carries `stress`, `variables`, `trial_data` and the pointer `tangent`,
which is null when no tangent is asked for. A part that the law does not declare is missing
from both aggregates, so a law without memory never names `variables`. `respond` returns
`mat::LawStatus::solved`, or `no_solution` when its local solve did not converge, and then the
outputs hold its last iterate.

`parameters_type`, when the law declares it, names its parameter structure. The vocabulary of
{doc}`../dev/style` applies to these structures. Physical input and constants are a `Spec` or
`Parameters`, and numerical knobs are `Options`.

The Menegotto–Pinto steel law {cite:p}`MenegottoPinto1973_SteelHysteresis` is a compact example.
Its type members come first.

```{literalinclude} ../../include/fall_n/mat/MenegottoPinto.hh
:language: cpp
:start-at: class MenegottoPinto {
:end-before: /// Number of strain components, one.
```

`respond` evaluates the stress from the committed history and writes the history that follows.
The law keeps the tangent of the trial, so `linearize` returns it without evaluating again.

```{literalinclude} ../../include/fall_n/mat/MenegottoPinto.hh
:language: cpp
:start-at: /// Response at a strain from the committed variables. See mat::ConstitutiveLaw.
:end-before: /// Initial elastic modulus E₀ [F/L²].
:dedent: 4
```

The header ends with an assertion of the concept, so that a member renamed later fails to
compile in the header of the law and not in an element.

```{literalinclude} ../../include/fall_n/mat/MenegottoPinto.hh
:language: cpp
:start-at: static_assert(LinearizableLaw<MenegottoPinto>
:end-at: static_assert(LinearizableLaw<MenegottoPinto>
```

A law that needs the whole continuum kinematics, and not only the Voigt strain, declares
`measures_type` and reads `in.measures`, a pointer that is null when the point is evaluated at a
strain alone. Any other law receives the strain that `make_strain` extracts from the
kinematics.

## From a law to a material

`fall_n::Material<Space>` holds one law behind a virtual interface
{cite:p}`Iglberger2023_DesignPrinciplesCpp`. Built from a law, `Material{law}` deduces its space
from `space_type`. It is immutable and keeps no state, and a copy of it is the same material.
The test `api.deduction` checks the deduced types.

```{literalinclude} ../../tests/api/deduction.cpp
:language: cpp
:start-at: /// Type that Material{L} deduces.
:end-before: /// True when Material{args...} deduces a class template argument and constructs.
```

The state belongs to the points that a material makes. `points(n, host)` gives the points of an
element or of a section in one block, and `point()` gives one `mat::MaterialPoint` on its own.
To drive your law alone with its type visible, ask the typed material:
`mat::LawMaterial{law}.point()` returns its variables by their type from `variables()`.
`Model{domain, material}` and the elements ask for their points themselves.

| What you write | What you get |
|---|---|
| `Material{law}` | the erased material, for meshes with several laws, frames and `fe2` |
| `Material{law, source}` | the same for a law with a host context, where `source(at)` computes the context of each point from its host. Without a source every point reads the neutral context of the law |
| `material.with(criterion)` | the material whose points also follow a `mat::PointCriterion` |
| `mat::LawMaterial<Law>{law}` | the material with the type of its law visible, whose points are a `mat::PointBlock<Law>` |
| `Model{domain, law}` | a model whose elements hold typed points, with no virtual call per point |

A point evaluates with `stress(k)` and `tangent(k)`, which change nothing, accepts a converged
strain with `commit(k)` and drops a pending trial with `revert()`. `variables()` reads its
committed internal variables and `set_variables` replaces them.

## State rules

A law follows the commit discipline of return mapping
{cite:p}`SimoHughes1998_ComputationalInelasticity`, which {doc}`../explanation/state` and
{doc}`../adr/0003-state-discipline` describe for the whole library. The points apply it, and
the law makes it possible by keeping these rules.

- `respond` is const and writes only into `out`. It reads `in.variables` and never changes
  them, whatever strain it receives.
- The same input gives the same output, bit for bit, whatever was evaluated in between and
  whatever `out` held before the call. The stress and the variables do not depend on whether
  the tangent is asked for.
- `out.variables` is the state that a commit at that strain stores. A point commits by
  promoting the trial that it already evaluated at the converged strain, or by evaluating
  there when the last trial was elsewhere.
- `linearize` gives the bits of the tangent that `respond` gives for the same trial.
- A law has no mutable member and no static local, so one object serves the points of several
  threads.

`mat::check_law` verifies these rules on a strain path that you give it, and it is part of the
library, so a law written outside it is checked the same way. The test `api.extension` does it
for a law of its own.

```{literalinclude} ../../tests/api/extension.cpp
:language: cpp
:start-at: TEST_CASE("a law written outside the library passes the checks of a law")
:end-before: TEST_CASE("a law with a host context runs typed and type-erased in a model, to the same bits")
```

**Virgin tangent.** `Material::initial_tangent()` returns D₀, the tangent of `respond` at zero
strain from value-initialized variables, and the elements assemble their linear stiffness K_0
from it. A value-initialized `variables_type` is therefore the virgin state of the law.

**State injection.** Two-scale analysis transfers the history of a point with
`set_variables(mat::AnyRef::from(α))`. `takes_variables()` tells whether the point keeps
variables, and without them `set_variables` throws `fall_n::Error` of kind `unsupported`.
`AnyRef::as<T>()` accepts only the exact type it was built from and throws `fall_n::Error`
of kind `usage` on any other. The test `mat.state_injection` drives this path. `set_variables`
leaves out what a failure criterion keeps: `take_history` passes both, for all the points of a
set at once.

```{literalinclude} ../../tests/mat/state_injection.cpp
:language: cpp
:start-at: TEST_CASE("a copy of the variables of a point is injected into another point")
:end-before: TEST_CASE("a point refuses variables that are not those of its law")
```

**Checkpoints.** The points of any law keep their accepted history in memory without more, as a
`mat::History`. To write it in a file, the variables need a form as bytes. Plain numbers have
one. A type that holds anything else, such as a matrix of Eigen of fixed size, lists every field
once in a member that serves to write and to read:

```cpp
struct MyVariables {
    double kappa{0.0};
    Eigen::Vector<double, 6> eps_p = Eigen::Vector<double, 6>::Zero();

    template <class Visitor>
    void each_variable(Visitor&& visit) { visit(kappa, eps_p); }
};
static_assert(mat::Archivable<MyVariables>);
```

`mat::check_law` writes the variables along its path and reads them back, and reports a field
that the list leaves out as `mat::LawRule::archived`. Without the list, `History::unwritable_law()`
gives the name of the law and `History::write` throws `fall_n::Error` of kind `usage` with it.

**Output.** The variables of a law write the fields that they export through a free function
next to their definition, found by argument-dependent lookup. `fields(const Variables&,
mat::FieldSnapshot&)` fills the fields that the library names, and the header asserts
`mat::FieldSource<Variables>`, so a renamed member is a compile error instead of a field that
disappears from the output. The Kent–Park law writes its branch and history points this way.

```{literalinclude} ../../include/fall_n/mat/KentPark.hh
:language: cpp
:start-at: /// Writes the branch and the history points of a KentParkVariables into an output snapshot.
:end-at: static_assert(FieldSource<KentParkVariables>);
```

A field that the library does not name goes into a `mat::FieldSink` under a name of your own,
with `fields(const Variables&, mat::FieldSink&)`, and the VTK exporter writes it as
`qp_<name>` without knowing the law ({doc}`vtk`).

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
   declares `space_type`, documents every public member and asserts the concept it models.
   Doxygen fails the documentation job on an undocumented public entity.
2. **Umbrella.** `tools/umbrellas.py --write` adds the header to `include/fall_n/mat.hh` in
   dependency order, and the CI runs `tools/umbrellas.py --check`.
3. **Tests.** Add a case to `tests/mat/law_contract.cpp`, which runs `mat::check_law`, a case
   to `tests/mat/tangents.cpp` and, for a law with memory, a subcase to the first test of
   `tests/mat/state.cpp`. Tests of the response itself go in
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
cmake --build build-release --target test_mat_law_contract test_mat_tangents test_mat_state
ctest --test-dir build-release -R '^mat\.(law_contract|tangents|state)$' --output-on-failure
```
