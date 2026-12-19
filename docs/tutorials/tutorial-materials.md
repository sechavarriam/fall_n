# Tutorial 2 — Creating materials and assigning them to elements

::: note
This tutorial mirrors compiled, passing tests you can read alongside: `tests/test_material_strategy.cpp` (constructing sites, integrators and the type-erased `Material<>`), `tests/test_plasticity_composition.cpp` (building J2 plasticity by policy composition), `tests/test_element_heterogeneity.cpp` (the element commit/revert contract and heterogeneous containers), and `tests/test_reduced_rc_column_continuum_baseline.cpp` (per-element material assignment through a pre-built element container). Every snippet below is a near-verbatim adaptation of code from those tests.
:::

In Tutorial 1 you built a mesh and solved a model with a single material given to you as a black box. This tutorial opens that box. You will

- construct a linear elastic material from engineering constants ($E$, $\nu$),
- compose a nonlinear J2 elastoplastic material from orthogonal policies (yield criterion, hardening law, flow rule),
- wrap both into the type-erased handle `Material<ThreeDimensionalMaterial>`, understanding the separation between the *constitutive relation* (the math) and the *constitutive integrator* (the local algorithm),
- exercise the commit/rollback contract that every material inherits for free, and
- assign **different materials to different elements of the same mesh** — the mechanism the reinforced-concrete validation models use to put elastic concrete in hexahedra and steel in embedded truss bars.

Throughout, units follow the convention of the test suite: lengths in meters and moduli in **GPa**, so stresses come out in GPa and nodal forces in GN. The library itself is unit-agnostic — it only requires that you stay consistent.

## The material stack at a glance

fall_n deliberately splits "a material" into three independently swappable layers, glued together by one type-erased handle:

| Layer | What it owns | Example types | Swap axis |
|---|---|---|---|
| **Constitutive relation** | The law itself — $\sigma = f(\varepsilon)$, tangent $\partial\sigma/\partial\varepsilon$, internal-variable evolution | `ContinuumIsotropicRelation`, `PlasticityRelation<...>` | The physics |
| **Constitutive site** (`MaterialInstance`) | A relation handle plus per-point kinematic state storage | `ContinuumIsotropicElasticMaterial`, `J2PlasticMaterial3D` | How much history is stored |
| **Constitutive integrator** | The local algorithm — when and how state advances | `ElasticUpdate`, `InelasticUpdate`, custom | The update algorithm |
| **Erased handle** | Uniform runtime interface over (site, integrator) | `Material<ThreeDimensionalMaterial>` | — (this is the seam) |

Each layer is constrained by a C++23 concept (`ConstitutiveRelation`, `ConstitutiveIntegratorConcept`, …), so a wrong combination fails at compile time with a named requirement rather than deep inside a template instantiation.

## Step 1 — Construct a linear elastic material

The simplest useful material is 3-D isotropic linear elasticity. The named alias `ContinuumIsotropicElasticMaterial` is a *constitutive site*: a `MaterialInstance` that pairs `ContinuumIsotropicRelation` (which fills the constant $6\times 6$ stiffness matrix from $E$ and $\nu$) with `CommittedState` storage (only the last accepted strain is kept — all a path-independent law needs).

```cpp
#include "src/materials/LinealElasticMaterial.hh"

// Structural steel: E = 200 GPa, nu = 0.3
ContinuumIsotropicElasticMaterial steel_site{200.0, 0.3};
```

The constructor arguments forward straight to the relation, which precomputes the stiffness matrix once. You can probe the law directly at this level, without any mesh. Strains use Voigt notation — `Strain<6>` holds the three normal components followed by the three engineering shear components:

```cpp
Strain<6> eps_uniaxial;
eps_uniaxial.set_strain(
    (Eigen::Vector<double, 6>() << 0.001, -0.0003, -0.0003, 0.0, 0.0, 0.0)
        .finished());

auto sigma = steel_site.compute_response(eps_uniaxial);  // sigma = C * eps
auto C     = steel_site.C();                             // constant 6x6 tangent
```

The numbers are chosen to mean something. An axial strain $\varepsilon_{11} = 0.001$ with lateral strains $-\nu\,\varepsilon_{11} = -0.0003$ reproduces a *uniaxial stress* state, so the response is $\sigma_{11} = E\,\varepsilon_{11} = 0.200$ GPa (200 MPa) with all other components numerically zero — a one-line sanity check you can run against hand calculation.

**Why this shape.** `MaterialInstance<Relation, StatePolicy>` is one template serving solids, beam sections and shells alike — `TimoshenkoBeamMaterial3D` and `MindlinShellMaterial` are the same template with a different relation. Two things can be swapped here independently: the *relation* (any type satisfying `ElasticConstitutiveRelation`) and the *state policy* (`CommittedState` by default; `HistoryState` for unbounded history, `CircularHistoryPolicy<N>::Policy` for a fixed sliding window). The `C()` accessor exists only when the relation is elastic — it is a `requires`-guarded member, so calling it on a plastic site is a compile error, not a runtime surprise.

## Step 2 — Compose a nonlinear material (J2 plasticity)

Nonlinear materials in fall_n are built by *composition*, not inheritance. The general template is

```cpp
PlasticityRelation<MaterialPolicy, YieldCriterion, HardeningLaw, FlowRule>
```

and J2 (von Mises) plasticity with linear isotropic hardening is one point in that design space:

```cpp
#include "src/materials/constitutive_models/non_lineal/PlasticityRelation.hh"
#include "src/materials/constitutive_models/non_lineal/plasticity/VonMises.hh"
#include "src/materials/constitutive_models/non_lineal/plasticity/IsotropicHardening.hh"
#include "src/materials/constitutive_models/non_lineal/plasticity/AssociatedFlow.hh"

using J2Rel = PlasticityRelation<
    ThreeDimensionalMaterial, VonMises, LinearIsotropicHardening, AssociatedFlow>;

// E = 200 GPa, nu = 0.3, sigma_y0 = 0.250 GPa (250 MPa), H = 10 GPa
J2Rel mild_steel_rel{200.0, 0.3, 0.250, 10.0};
```

Physically this is a mild steel: the yield function is $f = \sigma_{eq} - \sigma_y(\bar\varepsilon^p)$ with $\sigma_{eq} = \sqrt{3J_2}$, hardening evolves as $\sigma_y = \sigma_{y0} + H\,\bar\varepsilon^p$, and plastic flow is associated (normal to the yield surface). First yield occurs at $\varepsilon_y = \sigma_{y0}/E = 0.00125$, so a strain of $0.01$ — the standard probe in the tests — is eight times the yield strain and lands deep in the plastic regime.

Because the axes are orthogonal, you can vary one policy while holding the others fixed. This is how the tests build perfect plasticity and strong hardening from the same relation:

```cpp
J2Rel perfect  {200.0, 0.3, LinearIsotropicHardening{0.250, 0.0}};   // H = 0
J2Rel hardening{200.0, 0.3, LinearIsotropicHardening{0.250, 100.0}}; // H = 100 GPa
```

For everyday use you rarely spell the composition out — the library provides the named site alias, which wraps the relation in a `MaterialInstance` exactly as Step 1 did for elasticity:

```cpp
J2PlasticMaterial3D mild_steel_site{200.0, 0.3, 0.250, 10.0};
```

**Why this shape.** `PlasticityRelation` has two further optional slots — a `YieldFunction` policy and a `ReturnAlgorithm` policy — so even the return-mapping solver itself is replaceable (the tests swap in a Newton consistency solve and a finite-difference Jacobian and verify they reproduce the closed-form radial return to $10^{-9}$). Every slot is checked by a concept (`YieldCriterion`, `HardeningLaw`, `FlowRule`, `ReturnAlgorithmPolicy`), and the same composition instantiates in the 3-D and uniaxial-stress policies (a plane policy is rejected at compile time). Note also that `PlasticityRelation` is *externally state-driven*: the internal variables $\alpha = \{\varepsilon^p, \bar\varepsilon^p\}$ live in the constitutive **site**, not in the relation object — which is what makes per-Gauss-point state independence automatic later on.

## Step 3 — Wrap into the type-erased handle: relation vs integrator

A `Model` cannot be templated on every concrete material — a heterogeneous mesh needs one uniform material type. That type is `Material<ConstitutiveSpace>`, an *owning erased constitutive handle* that binds two things at construction:

```cpp
#include "src/materials/Material.hh"
#include "src/materials/ConstitutiveIntegrator.hh"

Material<ThreeDimensionalMaterial> steel     {steel_site,      ElasticUpdate{}};
Material<ThreeDimensionalMaterial> mild_steel{mild_steel_site, InelasticUpdate{}};
```

The second argument is the **constitutive integrator** — the local algorithm that decides how the site is evaluated and evolved. Its contract is three functions plus rollback, enforced by `ConstitutiveIntegratorConcept`:

| Call | Meaning |
|---|---|
| `compute_response(site, k)` | Trial response at kinematic state `k` — never mutates |
| `tangent(site, k)` | Algorithmic (consistent) tangent at `k` |
| `commit(site, k)` | Evolve internal variables after global convergence |
| `revert(site)` | Discard staged trial state, return to last committed |

The two stock integrators encode the two classic workflows. `ElasticUpdate` (an alias of `PassThroughIntegrator`) reads the law directly and makes `commit` a deliberate no-op — a path-independent material has nothing to evolve. `InelasticUpdate` (alias of `EmbeddedRelationIntegrator`) delegates `commit` to the relation's embedded return-mapping and keeps the site's committed-state carrier in sync.

Separating the two layers buys you real flexibility, verified in the tests:

- **Mix and match.** Wrapping a J2 site with `ElasticUpdate{}` is legal and meaningful — you get a material that yields on evaluation but whose history is frozen because commit never fires. The tests use exactly this to probe plastic response without state evolution.
- **Custom algorithms.** Any struct satisfying the concept is a valid integrator. Test 7 of `test_material_strategy.cpp` injects a `KinematicOnlyCommitIntegrator` that records strain history while suppressing constitutive evolution — no changes to the relation, the site, or `Material<>` required. This is the injection point where substepping or cutting-plane algorithms would plug in.
- **Value semantics.** Copying a `Material<>` deep-clones the underlying site and integrator (Prototype pattern). Two copies never share evolving state; the tests commit divergent strains into two copies and verify they respond differently afterwards. Explicit sharing of a read-mostly relation across sites is possible, but only through an opt-in `std::shared_ptr<Relation>` constructor — never implicitly by copy.

Non-owning views `MaterialRef` / `MaterialConstRef` provide the same erased interface over a borrowed site when you want to observe or drive a material someone else owns.

## Step 4 — The commit / revert contract

Every wrapped material obeys a strict two-phase protocol, and this is worth internalizing because the global solvers are built on it:

```cpp
Strain<6> eps_plastic;
eps_plastic.set_strain(
    (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
        .finished());

auto sigma_trial = mild_steel.compute_response(eps_plastic); // trial: const, repeatable
auto C_ep        = mild_steel.tangent(eps_plastic);          // consistent tangent

mild_steel.commit(eps_plastic);   // NOW the return-mapping evolves eps_p, eps_bar_p
mild_steel.revert();              // discard any staged trial, back to last commit
```

`compute_response` and `tangent` are `const` — you may call them as many times as Newton iterations require, at any trial strain, and the material's history does not move. Only `commit` mutates, and it is called exactly once per *converged* load step. `revert` restores the last committed state and is the escape hatch when a step diverges.

You never call these by hand in a real analysis. `ContinuumElement` exposes `commit_material_state(u_local)` and `revert_material_state()`, which walk the element's Gauss points, rebuild the kinematics from the converged displacement, and forward to each material point. One level up, `fall_n::NonlinearAnalysis` commits all elements after each converged increment and reverts them before retrying a bisected step (see `src/analysis/NLAnalysis.hh`). So when you write a new relation or a new integrator, you inherit load stepping, automatic bisection and dynamic-analysis restart behavior with zero additional code — provided your `commit`/`revert` honor the contract.

::: warning
The trial/committed split means an inelastic material answers `compute_response` from the *last committed* internal state, not from the last strain you happened to probe. If two evaluations at the same strain disagree, a stray `commit` happened in between. Conversely, a `commit` at strain $\varepsilon$ is self-consistent — re-evaluating at the same $\varepsilon$ afterwards returns the same stress (the return mapping is idempotent there), which the tests assert to $10^{-10}$.
:::

## Step 5 — Hand the material to a Model (uniform assignment)

The simplest `Model` constructor takes a domain and one default material, and wraps every geometric element with it:

```cpp
Domain<3> D;
create_unit_cube(D);   // 8 nodes, one LagrangeElement<3,2,2,2>, as in Tutorial 1

Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3> M{D, steel};
M.fix(bc::OnPlane{.axis = 0, .at = 0.0}); // clamp every node on the plane x = 0
M.setup();

// 0.5 GN total on the x = 1 face -> mean axial stress 0.5 GPa, strain ~ 0.25 %
const double f_per_node = 0.5 / 4.0;
for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
    M.apply_node_force(id, f_per_node, 0.0, 0.0);

fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain> nl{&M};
bool ok = nl.solve_incremental(2);   // 2 load steps; commit fires after each
```

"Uniform assignment" does **not** mean shared state. Inside the `ContinuumElement` constructor, the `Material<>` handle is *copied into every Gauss point* — each integration point owns an independent `MaterialPoint` holding its own deep clone. Under nonuniform strain fields, each Gauss point of a J2 material hardens by its own amount; the single handle you passed in is only the prototype. The same pattern with `J2PlasticMaterial3D` and `nl.solve_incremental(20, 4)` (20 steps, 4 bisection levels) is exercised end-to-end in `tests/test_nonlinear_validation.cpp`, Test 8, which verifies the plastic solution deflects more than the elastic reference at equal load.

**What is swappable here.** The material (this tutorial), the kinematic policy (`continuum::SmallStrain` → `TotalLagrangian` or `UpdatedLagrangian`, same model code), the quadrature (chosen per element at `make_element` time via `GaussLegendreCellIntegrator<2,2,2>`), and — next step — the element storage policy.

## Step 6 — Different materials on different elements

Now the heart of the tutorial. The mechanism fall_n uses for heterogeneous material assignment is **construction-time binding**: a material is bound to an element when the element object is built, because that is the moment the per-Gauss-point clones are made. There is no `set_material` mutator to call afterwards — the assignment is part of the element's identity. To get different materials on different elements, you build the element container yourself and hand it to the `Model` pre-built (its second constructor).

First, a mesh with two hexahedra sharing the face $x = 1$ — a bar of length 2 with unit cross-section:

```cpp
static void create_two_hex_bar(Domain<3>& D) {
    D.preallocate_node_capacity(12);
    //          id    x    y    z
    D.add_node( 0, 0.0, 0.0, 0.0);  D.add_node( 1, 1.0, 0.0, 0.0);
    D.add_node( 2, 2.0, 0.0, 0.0);  D.add_node( 3, 0.0, 1.0, 0.0);
    D.add_node( 4, 1.0, 1.0, 0.0);  D.add_node( 5, 2.0, 1.0, 0.0);
    D.add_node( 6, 0.0, 0.0, 1.0);  D.add_node( 7, 1.0, 0.0, 1.0);
    D.add_node( 8, 2.0, 0.0, 1.0);  D.add_node( 9, 0.0, 1.0, 1.0);
    D.add_node(10, 1.0, 1.0, 1.0);  D.add_node(11, 2.0, 1.0, 1.0);

    // Lexicographic (x-fastest) node ordering, as in Tutorial 1
    std::array<PetscInt, 8> conn_a{0, 1, 3, 4, 6, 7, 9, 10};   // x in [0,1]
    std::array<PetscInt, 8> conn_b{1, 2, 4, 5, 7, 8, 10, 11};  // x in [1,2]
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 0, conn_a.data());
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 1, conn_b.data());
    D.assemble_sieve();
}
```

Then build each element with its own material and collect them into a `std::vector<FEM_Element>` — the type-erased element wrapper that `MultiElementPolicy` models store:

```cpp
using ContinuumElemT =
    ContinuumElement<ThreeDimensionalMaterial, 3, continuum::SmallStrain>;
using HeteroModelT =
    Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3, MultiElementPolicy>;

Domain<3> D;
create_two_hex_bar(D);

Material<ThreeDimensionalMaterial> steel{
    ContinuumIsotropicElasticMaterial{200.0, 0.3}, ElasticUpdate{}};
Material<ThreeDimensionalMaterial> mild_steel{
    J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, InelasticUpdate{}};

std::vector<FEM_Element> elements;
elements.reserve(D.num_elements());
elements.emplace_back(ContinuumElemT{&D.element(0), steel});       // elastic hex
elements.emplace_back(ContinuumElemT{&D.element(1), mild_steel});  // J2 hex

HeteroModelT M{D, std::move(elements)};
M.fix(bc::OnPlane{.axis = 0, .at = 0.0});
M.setup();
```

This is precisely the pattern of `tests/test_reduced_rc_column_continuum_baseline.cpp`, which loops over a reinforced prism assigning elastic concrete (`Material<ThreeDimensionalMaterial>`) to the hexahedra and elastic steel (`Material<UniaxialMaterial>`) to `TrussElement` rebar lines — different *element types* carrying different *constitutive spaces* in the same `std::vector<FEM_Element>`, then `ModelT model{domain, std::move(elements)}`.

Three layers of modularity are in play, and it pays to see them separately:

1. **Per-element material** comes from the element constructor `ContinuumElemT{&geometry, material}`. Each call clones the handle into that element's Gauss points, so the elastic hex and the plastic hex evolve fully independent state.
2. **Per-model element storage** comes from the fourth `Model` template parameter, an `ElementPolicyLike` policy. The default `SingleElementPolicy<E>` stores `std::vector<E>` — zero indirection, and still perfectly capable of per-element materials as long as all elements share one concrete type. `MultiElementPolicy` stores `std::vector<FEM_Element>` and buys arbitrary type mixing for one virtual dispatch per call.
3. **The uniform contract** is what makes the mix solvable. `FEM_Element` erases any type satisfying the `FiniteElement` concept, which requires — among stiffness and force injection — `commit_material_state(Vec)` and `revert_material_state()`. The solver loop therefore treats the heterogeneous container exactly like a homogeneous one:

```cpp
Vec u_local;
DMGetLocalVector(M.get_plex(), &u_local);
VecSet(u_local, 0.0);

for (auto& elem : M.elements()) elem.commit_material_state(u_local);
for (auto& elem : M.elements()) elem.revert_material_state();

DMRestoreLocalVector(M.get_plex(), &u_local);
```

That sweep — commit everything, revert everything, uniformly, regardless of what is inside each wrapper — is Test 6 of `tests/test_element_heterogeneity.cpp`, and it is the invariant the incremental solvers rely on when they bisect a diverged step across a mixed mesh.

::: note
For meshes imported with physical groups (e.g. from Gmsh), `Model` also offers a third constructor taking a `std::map<std::string, MaterialT>` that assigns one material per physical-group name at wrapping time, with an optional default — see the constructor documentation in `src/model/Model.hh`. It is a convenience layer over the same construction-time binding described here.
:::

## Complete listing

```cpp
// materials_tutorial.cpp — material pipeline end to end.
// Mirrors tests/test_material_strategy.cpp, tests/test_element_heterogeneity.cpp
// and the element-container pattern of tests/test_reduced_rc_column_continuum_baseline.cpp.
//
// Units: m, GPa, GN.

#include <array>
#include <iostream>
#include <vector>

#include <petsc.h>

#include "header_files.hh"   // umbrella header, repo root on the include path

// ── Meshes ───────────────────────────────────────────────────────────────────

static void create_unit_cube(Domain<3>& D) {
    D.preallocate_node_capacity(8);
    D.add_node(0, 0.0, 0.0, 0.0);  D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);  D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);  D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);  D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 0, conn.data());
    D.assemble_sieve();
}

static void create_two_hex_bar(Domain<3>& D) {
    D.preallocate_node_capacity(12);
    D.add_node( 0, 0.0, 0.0, 0.0);  D.add_node( 1, 1.0, 0.0, 0.0);
    D.add_node( 2, 2.0, 0.0, 0.0);  D.add_node( 3, 0.0, 1.0, 0.0);
    D.add_node( 4, 1.0, 1.0, 0.0);  D.add_node( 5, 2.0, 1.0, 0.0);
    D.add_node( 6, 0.0, 0.0, 1.0);  D.add_node( 7, 1.0, 0.0, 1.0);
    D.add_node( 8, 2.0, 0.0, 1.0);  D.add_node( 9, 0.0, 1.0, 1.0);
    D.add_node(10, 1.0, 1.0, 1.0);  D.add_node(11, 2.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn_a{0, 1, 3, 4, 6, 7, 9, 10};
    std::array<PetscInt, 8> conn_b{1, 2, 4, 5, 7, 8, 10, 11};
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 0, conn_a.data());
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 1, conn_b.data());
    D.assemble_sieve();
}

// ── Part A: the material pipeline, no mesh required ─────────────────────────

static void explore_materials() {
    // 1. Elastic site: E = 200 GPa, nu = 0.3
    ContinuumIsotropicElasticMaterial steel_site{200.0, 0.3};
    Material<ThreeDimensionalMaterial> steel{steel_site, ElasticUpdate{}};

    // Uniaxial probe: eps_lat = -nu * eps_ax  ->  sigma_11 = E * eps_ax = 0.2 GPa
    Strain<6> eps_uniaxial;
    eps_uniaxial.set_strain(
        (Eigen::Vector<double, 6>() << 0.001, -0.0003, -0.0003, 0.0, 0.0, 0.0)
            .finished());

    auto sigma = steel.compute_response(eps_uniaxial);
    std::cout << "elastic sigma_11 = " << sigma[0] << " GPa (expected 0.200)\n";

    // 2. J2 plasticity: sigma_y0 = 250 MPa, H = 10 GPa; yield strain 0.00125
    J2PlasticMaterial3D mild_steel_site{200.0, 0.3, 0.250, 10.0};
    Material<ThreeDimensionalMaterial> mild_steel{mild_steel_site, InelasticUpdate{}};

    // 8x the yield strain -> deep plastic regime
    Strain<6> eps_plastic;
    eps_plastic.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());

    auto sigma_trial = mild_steel.compute_response(eps_plastic); // trial only
    auto C_ep        = mild_steel.tangent(eps_plastic);          // consistent tangent
    auto C_e         = mild_steel.C();                           // elastic tangent
    std::cout << "||C_ep - C_e|| = " << (C_ep - C_e).norm()
              << " (> 0: consistent tangent differs beyond yield)\n";

    mild_steel.commit(eps_plastic);   // return-mapping evolves eps_p, eps_bar_p
    mild_steel.revert();              // discard staged trial state
    (void)sigma_trial;
}

// ── Part B: uniform assignment + incremental solve ──────────────────────────

static void solve_uniform_cube() {
    Domain<3> D;
    create_unit_cube(D);

    Material<ThreeDimensionalMaterial> steel{
        ContinuumIsotropicElasticMaterial{200.0, 0.3}, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3> M{D, steel};
    M.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 0.5 / 4.0;          // 0.5 GN total on face x = 1
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.apply_node_force(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain> nl{&M};
    const bool ok = nl.solve_incremental(2);      // commit fires per converged step
    std::cout << "uniform cube solve: " << (ok ? "converged" : "FAILED") << "\n";
}

// ── Part C: heterogeneous assignment, one material per element ──────────────

static void build_heterogeneous_bar() {
    using ContinuumElemT =
        ContinuumElement<ThreeDimensionalMaterial, 3, continuum::SmallStrain>;
    using HeteroModelT =
        Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3, MultiElementPolicy>;

    Domain<3> D;
    create_two_hex_bar(D);

    Material<ThreeDimensionalMaterial> steel{
        ContinuumIsotropicElasticMaterial{200.0, 0.3}, ElasticUpdate{}};
    Material<ThreeDimensionalMaterial> mild_steel{
        J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, InelasticUpdate{}};

    // Construction-time binding: each element clones its material
    // into its own Gauss points.
    std::vector<FEM_Element> elements;
    elements.reserve(D.num_elements());
    elements.emplace_back(ContinuumElemT{&D.element(0), steel});       // x in [0,1]
    elements.emplace_back(ContinuumElemT{&D.element(1), mild_steel});  // x in [1,2]

    HeteroModelT M{D, std::move(elements)};
    M.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    // The uniform commit/revert contract holds across the mixed container.
    Vec u_local;
    DMGetLocalVector(M.get_plex(), &u_local);
    VecSet(u_local, 0.0);

    for (auto& elem : M.elements()) elem.commit_material_state(u_local);
    for (auto& elem : M.elements()) elem.revert_material_state();

    DMRestoreLocalVector(M.get_plex(), &u_local);
    std::cout << "heterogeneous bar: commit/revert sweep over "
              << M.num_elements() << " elements OK\n";
}

// ── main ─────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    PetscInitialize(&argc, &argv, nullptr, nullptr);

    explore_materials();        // no PETSc runtime strictly needed for this part
    solve_uniform_cube();
    build_heterogeneous_bar();

    PetscFinalize();
    return 0;
}
```

Build and link exactly as in the installation guide (the `fall_n::fall_n` target provides the include path and MPI + PETSc + Eigen + VTK). Expected output: an elastic $\sigma_{11}$ of 0.200 GPa, a strictly positive tangent difference beyond yield, a converged two-step solve, and a clean commit/revert sweep over the mixed bar.

## Where to go next

- **Load stepping and bisection on inelastic models** — `tests/test_nonlinear_validation.cpp` drives `J2PlasticMaterial3D` through `solve_incremental(20, 4)` and deliberately forces a diverged step to show the revert-and-bisect recovery you inherited in Step 4.
- **Finite-strain kinematics** — `tests/test_snes_hyperelastic.cpp` swaps `continuum::SmallStrain` for `TotalLagrangian`/`UpdatedLagrangian` with hyperelastic relations, touching nothing in the material pipeline of this tutorial.
- **Custom integrators and state storage** — Tests 6 and 7 of `tests/test_material_strategy.cpp` are the reference for injecting your own `ConstitutiveIntegratorConcept` type and for choosing `HistoryState`, `CircularHistoryPolicy<N>` or `TrialCommittedState` storage per site.
- **Structural sections** — the same `MaterialInstance` template drives `TimoshenkoBeamMaterial3D` beams and `TrussElement` bars; `tests/test_rc_fiber_frame_nonlinear.cpp` and `tests/test_reduced_rc_column_continuum_baseline.cpp` show them mixed with continuum elements in one model.
- **Writing a new constitutive relation** — see the extension guides in the documentation; the concepts to satisfy are `ConstitutiveRelation` (always) plus `ElasticConstitutiveRelation` or `InelasticConstitutiveRelation`, after which everything in this tutorial — type erasure, commit/revert, per-element assignment — applies to your material unchanged.
