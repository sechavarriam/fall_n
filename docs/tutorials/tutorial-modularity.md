# Tutorial 4 — One model, many configurations: exploiting the modularity

::: note
This tutorial mirrors five compiled, passing tests you can read alongside —
`tests/test_beam_axis_quadrature.cpp` and `tests/test_timoshenko_beam_n.cpp`
(quadrature families), `tests/test_snes_hyperelastic.cpp` (kinematic
policies), `tests/test_nonlinear_solve_policy.cpp` (solver profiles), and
`tests/test_incremental_control.cpp` (incremental control). Every snippet
below is a near-verbatim adaptation of code from those tests or from the
headers they exercise.
:::

The previous tutorials each built one working program. This one demonstrates
the property that makes those programs worth building — in fall_n, the
decisions that define an analysis live on **independent axes**, and each axis
can be changed without touching the others. You will take two deliberately
tiny models (a single beam element and a single hex element) and reconfigure
them four times.

| Axis | What you change | What stays fixed | The seam |
|---|---|---|---|
| (a) Quadrature family | the integrator type handed to `ElementGeometry` | nodes, element, section, material | compile-time selector `BeamAxisQuadratureT` |
| (b) Kinematic policy | one template argument of `Model` / `NonlinearAnalysis` | mesh, BCs, loads, material, solver | `KinematicPolicyConcept` |
| (c) Solver strategy | a `std::vector<NonlinearSolveProfile>` | model, physics, control scheme | typed profiles applied to SNES/KSP/PC |
| (d) Incremental control | the control policy object passed to `solve_incremental` | model, solver | `IncrementalControlPolicy` concept |

You will learn where each seam is, why it is shaped the way it is, and — in
the closing section — why the compiler itself polices the combinations, so
that an unsupported pairing is a build error rather than a silent wrong
answer.

Units throughout are the GPa–m–GN system used by the test suite. A force of
$0.02$ then means $20\,\text{MN}$, and $E = 200$ means steel.

## Step 1 — The fixed substrate

Two one-element models carry the whole tutorial.

**The beam.** A straight three-node (quadratic) Timoshenko beam of length
$L = 5\,\text{m}$ with a solid 10 cm × 10 cm steel section. In GPa–m units
the section constants are $A = 0.01\,\text{m}^2$,
$I_y = I_z = 8.33\times10^{-6}\,\text{m}^4$ (that is $a^4/12$ for
$a = 0.1\,\text{m}$), $J = 1.41\times10^{-5}\,\text{m}^4$
($\approx 0.141\,a^4$), and shear correction factors $5/6$. This gives
$EA = 2\,\text{GN}$ and $EI \approx 1.67\,\text{MN·m}^2$. The fixture is
templated on the axis integrator — that template parameter *is* axis (a):

```cpp
#include "src/validation/BeamValidationSupport.hh"   // narrow beam-slice umbrella

template <typename AxisQuadrature>
struct ThreeNodeBeam {
    Node<3> n0, n1, n2;
    LagrangeElement3D<3> element;
    AxisQuadrature integrator;          // ← the only thing that varies
    ElementGeometry<3> geom;

    TimoshenkoBeamMaterial3D section{200.0, 80.0, 0.01,
                                     8.33e-6, 8.33e-6, 1.41e-5,
                                     5.0/6.0, 5.0/6.0};
    Material<TimoshenkoBeam3D> mat{section, ElasticUpdate{}};

    explicit ThreeNodeBeam(double L)
        : n0{0, 0.0, 0.0, 0.0}
        , n1{1, L/2.0, 0.0, 0.0}
        , n2{2, L, 0.0, 0.0}
        , element{std::optional<std::array<Node<3>*, 3>>{
              std::array<Node<3>*, 3>{&n0, &n1, &n2}}}
        , geom{element, integrator}
    {
        geom.set_sieve_id(0);
    }

    auto make_beam() { return TimoshenkoBeamN<3>{&geom, mat}; }
};
```

**The cube.** A unit cube $[0,1]^3$ meshed with one hex8 element and 2×2×2
Gauss points, clamped on the $x=0$ face and pulled in tension on the $x=1$
face. This is the exact mesh of `test_snes_hyperelastic.cpp`:

```cpp
#include "header_files.hh"                        // Domain, Model, NonlinearAnalysis, ...
#include "src/continuum/HyperelasticRelation.hh"  // SVKRelation, NeoHookeanRelation

static constexpr std::size_t DIM  = 3;
static constexpr std::size_t NDOF = DIM;

static void create_unit_cube(Domain<DIM>& D) {
    D.preallocate_node_capacity(8);
    D.add_node(0, 0.0, 0.0, 0.0);   D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);   D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);   D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);   D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 0, conn.data());
    D.assemble_sieve();
}
```

A total force of $0.02\,\text{GN}$ ($20\,\text{MN}$) spread over the four
$x=1$ nodes produces a nominal stress of $20\,\text{MPa}$ on the
$1\,\text{m}^2$ face, hence a strain of
$\varepsilon = \sigma/E = 10^{-4}$ and an end displacement of about
$0.1\,\text{mm}$. Keep these numbers in mind — they let you sanity-check
every configuration below against the same physical answer.

Nothing in either fixture names a quadrature family, a kinematic
formulation, a solver, or a loading protocol. Those all arrive later, from
outside. That is the design.

## Step 2 — Axis (a): the quadrature family on the beam axis

`TimoshenkoBeamN<N>` places its $N-1$ **section stations** (material
sections and shear tying points) wherever the axis quadrature puts its
integration points. The element does not hard-code Gauss–Legendre — it asks
the geometry. Swapping the family therefore *moves the sections*, which has
real structural meaning. Gauss–Legendre stations are interior. Gauss–Lobatto
puts stations at both member ends, where plastic hinges form in frames.
Gauss–Radau pins a station at exactly one end.

The four families live behind one compile-time selector in
`src/numerics/numerical_integration/BeamAxisQuadrature.hh`:

```cpp
#include "src/numerics/numerical_integration/BeamAxisQuadrature.hh"

using LobattoAxis =
    BeamAxisQuadratureT<BeamAxisQuadratureFamily::GaussLobatto, 2>;
// LobattoAxis is exactly GaussLobattoCellIntegrator<2>

using Traits =
    BeamAxisQuadratureTraits<BeamAxisQuadratureFamily::GaussLobatto, 2>;
static_assert(Traits::num_points == 2);
static_assert(Traits::includes_left_endpoint && Traits::includes_right_endpoint);
static_assert(Traits::polynomial_exactness_degree == 1);   // trapezoidal rule
```

The traits encode what each family can integrate exactly on the reference
interval $[-1, 1]$:

| Family | Points | Exact through degree | End stations |
|---|---|---|---|
| `GaussLegendre` | $n$ | $2n-1$ | none |
| `GaussLobatto` | $n$ | $2n-3$ | both ($n \ge 2$) |
| `GaussRadauLeft` | $n$ | $2n-2$ | left |
| `GaussRadauRight` | $n$ | $2n-2$ | right |

(For $n=1$ every family degenerates to the midpoint rule, exact through
degree 1.) You pay for endpoint stations with polynomial accuracy at equal
$n$ — Lobatto with 2 points is only the trapezoidal rule. The test verifies
each family against $\int_{-1}^{1}\xi^d\,d\xi$ up to its declared degree, and
you can reproduce that check in three lines because every integrator is a
callable:

```cpp
template <typename Quadrature>
double integrate_monomial(int degree) {
    Quadrature q;
    return q([&](std::span<const double> xi) {
        return std::pow(xi[0], degree);
    });
}
```

Now the actual swap. Three beams, one fixture, one changed type:

```cpp
ThreeNodeBeam<GaussLegendreCellIntegrator<2>> legendre{5.0};
ThreeNodeBeam<GaussLobattoCellIntegrator<2>>  lobatto{5.0};
// Radau demonstrated on a 4-node beam (3 stations), as in the test:
FourNodeBeam<GaussRadauCellIntegrator<3, GaussRadau::Endpoint::Left>> radau{5.0};
```

`FourNodeBeam` is the 4-node analogue of the fixture above — same body, one more
node and `TimoshenkoBeamN<4>`; it is spelled out in the complete listing at the
end of this tutorial. The node count and the rule size are not independent:
`TimoshenkoBeamN<N>` integrates on $N-1$ stations, so a 3-node beam pairs with a
2-point rule and a 4-node beam with a 3-point rule.

The element's reduced shear-interpolation basis is built on whatever station
coordinates the geometry reports, so it follows the swap automatically:

```cpp
auto beam = lobatto.make_beam();
const auto& basis = beam.shear_interpolation_basis();
// basis.x(0) == -1.0 and basis.x(1) == +1.0 — Lobatto stations sit at the ends
// (Legendre would give ±1/√3 ≈ ±0.577; Radau-Left starts at exactly -1)

for (std::size_t i = 0; i < basis.size(); ++i)
    assert(basis.x(i) == beam.geometry().reference_integration_point(i)[0]);
```

Under every family the element still passes the same physics checks — a
symmetric $18\times18$ (or $24\times24$) stiffness with exactly six zero
eigenvalues for the six rigid-body modes. Run `beam.K()` and verify if you
like; the tests do.

::: warning
The family is free, the point *count* is not. `TimoshenkoBeamN<N>` requires
exactly $N-1$ axis points and its constructor throws
`std::invalid_argument{"TimoshenkoBeamN: geometry quadrature must use exactly
N-1 integration points."}` otherwise —
`test_quadrature_contract_N2` in `tests/test_timoshenko_beam_n.cpp`
deliberately builds a 2-node beam on a 2-point rule to prove it. The family
is a type (checked at compile time). The count is data held by
`ElementGeometry`, so it is guarded at construction instead.
:::

**What is swappable here, and what is not.** The integrator type is the free
axis. The element (`TimoshenkoBeamN<3>`), the section material
(`Material<TimoshenkoBeam3D>`), and the assembly policy stay untouched. The
same `GaussLegendreCellIntegrator` family also drives the cube's volume
integration (`GaussLegendreCellIntegrator<2,2,2>` in `create_unit_cube`) —
one quadrature vocabulary, every element family.

## Step 3 — Axis (b): the kinematic policy on the cube

The continuum element delegates all strain–measure decisions to a
**kinematic policy** — a stateless struct of static methods satisfying
`continuum::KinematicPolicyConcept` (`src/continuum/KinematicPolicy.hh`).
`SmallStrain` computes $\varepsilon = \nabla^s u$ with $F = I$.
`TotalLagrangian` computes the deformation gradient and Green–Lagrange
strain $E = \tfrac{1}{2}(F^\top F - I)$ plus the geometric stiffness. The
policy appears as one template argument, in two places.

Here is the small-strain solve, condensed from Test 2 of
`test_snes_hyperelastic.cpp`. The material is Saint Venant–Kirchhoff routed
through the type-erased `Material<>` wrapper:

```cpp
Domain<DIM> D;
create_unit_cube(D);

auto svk = continuum::SaintVenantKirchhoff<3>::from_E_nu(200.0, 0.3);
MaterialInstance<continuum::SVKRelation<3>> svk_instance{svk};
Material<ThreeDimensionalMaterial> mat{svk_instance, ElasticUpdate{}};

Model<ThreeDimensionalMaterial, continuum::SmallStrain, NDOF> M{D, mat};
M.fix_x(0.0);                                   // clamp the x = 0 face
M.setup();
for (std::size_t id : {1ul, 3ul, 5ul, 7ul})     // 20 MN total on the x = 1 face
    M.apply_node_force(id, 0.02 / 4.0, 0.0, 0.0);

fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain> nl{&M};
nl.solve();
```

And here is the finite-strain version. Diff the two blocks — the mesh
builder, the material, the boundary conditions, and the load are
byte-identical. Two template arguments changed:

```cpp
Model<ThreeDimensionalMaterial, continuum::TotalLagrangian, NDOF> M{D, mat};
// ... fix_x, setup, apply_node_force exactly as above ...
fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::TotalLagrangian> nl{&M};
nl.solve();
```

If the double mention bothers you, hoist the axis into an alias and the swap
becomes a single token:

```cpp
template <typename Kinematics>
using CubeModel    = Model<ThreeDimensionalMaterial, Kinematics, NDOF>;
template <typename Kinematics>
using CubeAnalysis = fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, Kinematics>;
```

**What the numbers should do.** At $20\,\text{MPa}$ the two formulations
agree to better than $0.1\,\%$ — geometric nonlinearity enters at
$O(\varepsilon^2)$ and $\varepsilon = 10^{-4}$ here. That agreement is
itself a regression check in the test (`rel_err < 1e-3`). Push the load to
$2\,\text{GN}$ (an artificial $\sim 1\,\%$ strain regime, useful precisely
because the formulations then *disagree*) and Tests 5–6 show the
Total-Lagrangian model converging under incremental loading,
`nl.solve_incremental(5)`.

**Why this swap is independent of the others.** The material axis is
orthogonal too — Test 4 replaces SVK with Neo-Hookean by changing only the
two material lines (`CompressibleNeoHookean<3>` /
`NeoHookeanRelation<3>`), and SVK under `SmallStrain` reproduces linear
elasticity to $10^{-8}$ relative error because Green–Lagrange degenerates to
$\varepsilon$. The policy is consumed through a concept, not a base class,
so each `Model` instantiation compiles the chosen strain measure straight
into the element loop with no virtual dispatch.

## Step 4 — Axis (c): the solver strategy as a list of typed profiles

Solver configuration in fall_n is **data, not global state**. A
`NonlinearSolveProfile` (`src/analysis/NonlinearSolvePolicy.hh`) is a plain
value that declares the SNES method, line search, tolerances, and the linear
solver inside each Newton step:

```cpp
#include "src/analysis/NonlinearSolvePolicy.hh"

auto profile = fall_n::make_newton_backtracking_profile("cube_newton_bt");
profile.rtol = 1.0e-8;     // relative residual drop
profile.atol = 1.0e-10;    // absolute residual norm (GN in these units)
profile.max_iterations = 100;
// The default linear solve is direct — profile.ksp_type == KSPPREONLY,
// profile.pc_type == PCLU — so no PETSc command-line options are needed.
```

`NonlinearAnalysis` takes a *list* of profiles and tries them in order until
one attempt is accepted, per increment and even per bisection attempt:

```cpp
nl.set_solve_profiles({
    fall_n::make_newton_basic_profile(),          // cheapest first
    fall_n::make_newton_backtracking_profile(),
    fall_n::make_newton_l2_profile(),
    fall_n::make_newton_trust_region_profile(),   // most robust last
});
```

This basic → backtracking → l2 → trust-region cascade is exactly the one the
validated reduced-column baseline promotes
(`main_rc_column_multiscale.cpp`). Pass an empty list and you get the
canonical default, a single Newton-with-backtracking profile. The
per-attempt diagnostics record which profile finally converged
(`last_solver_profile_label`), so a cascade is auditable after the fact.

Two refinements worth knowing, both regression-tested in
`tests/test_nonlinear_solve_policy.cpp` and
`tests/test_incremental_control.cpp`.

A **scalable preset** swaps the direct factorization for FGMRES with an
additive-Schwarz preconditioner and LU subdomain solves — and the test
asserts it is *not* a factor-storage promotion in disguise:

```cpp
const auto scalable = fall_n::make_newton_l2_gmres_asm_profile("cube_l2_asm");
// scalable.ksp_type == KSPFGMRES, scalable.pc_type == PCASM,
// subdomain solves KSPPREONLY + PCLU, overlap 1, options prefixed "fall_n_asm_"
assert(!fall_n::profile_uses_factor_preconditioner(scalable));
```

A **typed small-residual acceptance policy** handles the awkward case where
PETSc reports a negative reason (a line-search safeguard tripped) even
though $\lVert F \rVert$ is already negligible:

```cpp
auto tolerant = fall_n::make_newton_backtracking_profile();
tolerant.atol = 1.0e-10;
tolerant.small_residual_acceptance = {
    .absolute_function_norm_threshold = 0.0,
    .profile_atol_multiplier = 100.0,      // accept when ||F|| ≤ 100 · atol
    .accept_diverged_line_search = true,   // ...and only for this SNES reason
    .accept_diverged_tr_delta = false,
    .accept_diverged_dtol = false};
```

`fall_n::assess_nonlinear_solve_attempt(profile, reason, function_norm)`
applies the rule. The point of putting this on the profile is
methodological — the acceptance decision is declared, versioned, and reused,
instead of hiding as an ad hoc `if (residual < ...)` inside some driver.

**What stays fixed.** The model, the kinematics, and the control scheme know
nothing about profiles. You can hand the same cascade to the small-strain
and the Total-Lagrangian analyses from Step 3 unchanged.

## Step 5 — Axis (d): incremental control via `make_control`

`solve_incremental` walks a control parameter $p$ from 0 to 1 in steps, with
automatic bisection on failure. *What $p$ means* is the fourth axis, a
policy satisfying one concept (`src/analysis/IncrementalControl.hh`):

```cpp
template <typename S, typename ModelT>
concept IncrementalControlPolicy = requires(
    S& scheme, double p, Vec f_full, Vec f_ext, ModelT* model)
{
    scheme.apply(p, f_full, f_ext, model);
};
```

The contract carries one crucial invariant. `apply(p, ...)` must be
**absolute** — calling it fully determines the system state for that $p$,
independent of history. That is what makes bisection rollback trivial; the
driver never needs to save and restore control state.

The three built-ins, straight from `tests/test_incremental_control.cpp`:

```cpp
fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain> nl{&M};

nl.solve_incremental(3);                              // LoadControl by default
nl.solve_incremental(3, 4, fall_n::LoadControl{});    // identical, spelled out

// Pushover — drive node 1, dof 0 (x) to 5 mm, no external force at all
nl.solve_incremental(5, 4, fall_n::DisplacementControl{1, 0, 0.005});
```

::: warning
`DisplacementControl` only *updates* an imposed value. The controlled DOF
must be constrained before `setup()` so the DM section excludes it from the
unknowns — `M.constrain_dof(1, 0, 0.0);` before `M.setup();`. The test
verifies that each such constraint removes exactly one PETSc global unknown.
:::

For anything else you rarely need a new class. Wrap a lambda:

```cpp
// Custom protocol — square-root load ramp (finer force resolution near p = 1)
auto sqrt_ramp = fall_n::make_control(
    [](double p, Vec f_full, Vec f_ext, auto* /*model*/) {
        VecCopy(f_full, f_ext);
        VecScale(f_ext, std::sqrt(p));
    });

nl.solve_incremental(5, 4, sqrt_ramp);
```

The lambda receives the reference force vector, the external force vector to
fill, and the model pointer, so it can rescale loads, impose displacement
histories, or both — this is how the cyclic validation drivers impose their
drift protocols without any new control types. To observe the path, attach a
step callback that fires after each converged increment:

```cpp
nl.set_step_callback([&](int step, double p, const auto& model) {
    // e.g. record p versus a monitored displacement
});
```

And because the seam is a concept, conformance is checkable at compile time
(Test 8 does exactly this):

```cpp
using ModelT = Model<ThreeDimensionalMaterial, continuum::SmallStrain, NDOF>;
static_assert(fall_n::IncrementalControlPolicy<fall_n::LoadControl, ModelT>);
static_assert(fall_n::IncrementalControlPolicy<fall_n::DisplacementControl, ModelT>);
```

An `ArcLengthControl` (Riks/Crisfield) rides the same seam for
limit-point problems — same `apply` contract, extra corrector machinery.

## Step 6 — Why the swaps are cheap, and what refuses to compile

All four axes share one mechanism. Each seam is a **concept**, resolved at
compile time. `TimoshenkoBeamN` `static_assert`s that it satisfies
`FiniteElement`. `KinematicPolicy.hh` `static_assert`s
`KinematicPolicyConcept<SmallStrain>` and
`KinematicPolicyConcept<TotalLagrangian>`. Your control lambda is checked
against `IncrementalControlPolicy` at the `solve_incremental` call site. No
virtual tables sit in the element loop — each configuration is a distinct
instantiation with the policy code inlined, so flexibility costs nothing at
run time. Where a decision genuinely is run-time data (the solver cascade,
the station *count*), it is a typed value with a guarded constructor
instead.

Concepts also give the library a second power — **refusing combinations that
were never audited**. The primary audit trait defaults to unavailable, and
only reviewed (family, policy) pairs specialize it:

```cpp
template <ElementFamilyKind Family, typename Policy>
struct FamilyKinematicPolicyAuditTraits {
    static constexpr bool available = false;   // unaudited pairs opt out
    // ...
};
// beam_1d specializes SmallRotation and Corotational only;
// continuum_solid_3d specializes SmallStrain, TotalLagrangian,
// UpdatedLagrangian, and Corotational.
```

Element templates then demand an audited pairing in their `requires` clause.
This is `BeamElement`'s actual signature (`src/elements/BeamElement.hh`):

```cpp
template <typename BeamPolicy,
          std::size_t Dim = BeamPolicy::dim,
          typename KinematicPolicy = beam::SmallRotation,
          typename AsmPolicy = assembly::DirectAssembly>
    requires beam::BeamKinematicPolicyConcept<KinematicPolicy> &&
             continuum::FamilyNormativelySupportedKinematicPolicy<
                 continuum::ElementFamilyKind::beam_1d,
                 KinematicPolicy>
class BeamElement { /* ... */ };
```

So this line is a *compile error*, not a runtime surprise:

```cpp
// error: constraints not satisfied — the beam_1d family has no audited
// TotalLagrangian row, so this type simply does not exist:
BeamElement<TimoshenkoBeam3D, 3, continuum::TotalLagrangian> bad{&geom, mat};
```

The same philosophy extends up to the validation plan. The compile-time
catalog `src/validation/ReducedRCColumnStructuralMatrixCatalog.hh`
enumerates every (node count × quadrature family × formulation) cell of the
beam family — 9 × 4 × 4 rows — and *keeps the unsupported ones in the
matrix on purpose*, tagged `unavailable_in_current_family` with a written
rationale ("TotalLagrangian and UpdatedLagrangian are not current runtime
formulations for the beam family; enabling them would require a distinct
finite-kinematics beam path rather than a trivial flag"). The type system
rejects the combination, and the catalog documents *that* it is rejected and
why, so neither the code nor the thesis over-claims.

The four axes you exercised are therefore cheap to swap precisely because
they are expensive to add — a new family, policy, profile, or control scheme
enters through a concept, an audit row, and a test, and only then becomes
one more type you can drop into the fixtures above.

## Complete listing

Two programs, mirroring the two test binaries. Compile them like any fall_n
executable — include paths rooted at the repository, linked against the
`fall_n::multiscale_api` target (which brings MPI, PETSc, Eigen, and VTK).
The beam program needs no PETSc runtime initialization; the cube program
does.

**`configurations_beam.cpp` — axis (a)**

```cpp
// Mirrors tests/test_beam_axis_quadrature.cpp and test_timoshenko_beam_n.cpp.
#include <cmath>
#include <iostream>

#include <Eigen/Dense>

#include "src/validation/BeamValidationSupport.hh"

// 10 cm × 10 cm solid steel section, GPa–m–GN units.
template <typename AxisQuadrature>
struct ThreeNodeBeam {
    Node<3> n0, n1, n2;
    LagrangeElement3D<3> element;
    AxisQuadrature integrator;
    ElementGeometry<3> geom;

    TimoshenkoBeamMaterial3D section{200.0, 80.0, 0.01,
                                     8.33e-6, 8.33e-6, 1.41e-5,
                                     5.0/6.0, 5.0/6.0};
    Material<TimoshenkoBeam3D> mat{section, ElasticUpdate{}};

    explicit ThreeNodeBeam(double L)
        : n0{0, 0.0, 0.0, 0.0}
        , n1{1, L/2.0, 0.0, 0.0}
        , n2{2, L, 0.0, 0.0}
        , element{std::optional<std::array<Node<3>*, 3>>{
              std::array<Node<3>*, 3>{&n0, &n1, &n2}}}
        , geom{element, integrator}
    { geom.set_sieve_id(0); }

    auto make_beam() { return TimoshenkoBeamN<3>{&geom, mat}; }
};

template <typename AxisQuadrature>
struct FourNodeBeam {
    Node<3> n0, n1, n2, n3;
    LagrangeElement3D<4> element;
    AxisQuadrature integrator;
    ElementGeometry<3> geom;

    TimoshenkoBeamMaterial3D section{200.0, 80.0, 0.01,
                                     8.33e-6, 8.33e-6, 1.41e-5,
                                     5.0/6.0, 5.0/6.0};
    Material<TimoshenkoBeam3D> mat{section, ElasticUpdate{}};

    explicit FourNodeBeam(double L)
        : n0{0, 0.0, 0.0, 0.0}
        , n1{1, L / 3.0, 0.0, 0.0}
        , n2{2, 2.0 * L / 3.0, 0.0, 0.0}
        , n3{3, L, 0.0, 0.0}
        , element{std::optional<std::array<Node<3>*, 4>>{
              std::array<Node<3>*, 4>{&n0, &n1, &n2, &n3}}}
        , geom{element, integrator}
    { geom.set_sieve_id(0); }

    auto make_beam() { return TimoshenkoBeamN<4>{&geom, mat}; }
};

template <typename Beam>
static bool stiffness_is_symmetric(Beam& beam, int ndofs) {
    auto K = beam.K();
    for (int i = 0; i < ndofs; ++i)
        for (int j = i + 1; j < ndofs; ++j)
            if (std::abs(K(i, j) - K(j, i)) > 1e-8) return false;
    return true;
}

int main() {
    const double L = 5.0;  // m

    ThreeNodeBeam<GaussLegendreCellIntegrator<2>> legendre{L};
    ThreeNodeBeam<GaussLobattoCellIntegrator<2>>  lobatto{L};
    FourNodeBeam<GaussRadauCellIntegrator<3, GaussRadau::Endpoint::Left>> radau{L};

    auto beam_gl = legendre.make_beam();
    auto beam_lo = lobatto.make_beam();
    auto beam_gr = radau.make_beam();

    // Station coordinates follow the family:
    //   Legendre → ±1/√3 (interior), Lobatto → ±1 (ends), Radau-L → first at −1.
    std::cout << "Legendre stations: " << beam_gl.shear_interpolation_basis().x(0)
              << ", " << beam_gl.shear_interpolation_basis().x(1) << "\n"
              << "Lobatto  stations: " << beam_lo.shear_interpolation_basis().x(0)
              << ", " << beam_lo.shear_interpolation_basis().x(1) << "\n"
              << "Radau-L  first station: "
              << beam_gr.shear_interpolation_basis().x(0) << "\n";

    std::cout << "K symmetric (Legendre 18x18): " << stiffness_is_symmetric(beam_gl, 18) << "\n"
              << "K symmetric (Lobatto  18x18): " << stiffness_is_symmetric(beam_lo, 18) << "\n"
              << "K symmetric (Radau-L  24x24): " << stiffness_is_symmetric(beam_gr, 24) << "\n";
    return 0;
}
```

**`configurations_cube.cpp` — axes (b), (c), (d)**

```cpp
// Mirrors tests/test_snes_hyperelastic.cpp and tests/test_incremental_control.cpp.
#include <array>
#include <cmath>
#include <iostream>

#include <petsc.h>

#include "header_files.hh"
#include "src/continuum/HyperelasticRelation.hh"

static constexpr std::size_t DIM  = 3;
static constexpr std::size_t NDOF = DIM;
static constexpr double E_modulus  = 200.0;   // GPa
static constexpr double nu_poisson = 0.3;

static void create_unit_cube(Domain<DIM>& D) {
    D.preallocate_node_capacity(8);
    D.add_node(0, 0.0, 0.0, 0.0);   D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);   D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);   D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);   D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 0, conn.data());
    D.assemble_sieve();
}

template <typename ModelT>
static double node_ux(ModelT& model, std::size_t node_idx) {
    auto& node = model.get_domain().node(node_idx);
    auto dof_idx = node.dof_index();
    std::array<double, DIM> u{};
    PetscInt idx[DIM];
    for (std::size_t i = 0; i < DIM; ++i) idx[i] = dof_idx[i];
    VecGetValues(model.state_vector(), static_cast<PetscInt>(DIM), idx, u.data());
    return u[0];
}

// Axis (b) is the template parameter. Axes (c) and (d) are configured inside.
template <typename Kinematics>
static double pull_cube(double total_force_gn) {
    Domain<DIM> D;
    create_unit_cube(D);

    auto svk = continuum::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
    MaterialInstance<continuum::SVKRelation<3>> svk_instance{svk};
    Material<ThreeDimensionalMaterial> mat{svk_instance, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial, Kinematics, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.apply_node_force(id, total_force_gn / 4.0, 0.0, 0.0);

    fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, Kinematics> nl{&M};

    // Axis (c): typed cascade, tried in order until an attempt is accepted.
    nl.set_solve_profiles({
        fall_n::make_newton_basic_profile(),
        fall_n::make_newton_backtracking_profile(),
        fall_n::make_newton_l2_profile(),
        fall_n::make_newton_trust_region_profile(),
    });

    // Axis (d): sqrt load ramp via a lambda-based control scheme.
    auto sqrt_ramp = fall_n::make_control(
        [](double p, Vec f_full, Vec f_ext, auto* /*model*/) {
            VecCopy(f_full, f_ext);
            VecScale(f_ext, std::sqrt(p));
        });

    if (!nl.solve_incremental(5, 4, sqrt_ramp))
        std::cerr << "  load path did not converge\n";

    return node_ux(M, 1);
}

// Displacement-controlled pushover of the same cube.
static double push_cube(double target_disp_m) {
    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial elastic{E_modulus, nu_poisson};
    Material<ThreeDimensionalMaterial> mat{elastic, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial, continuum::SmallStrain, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.constrain_dof(1, 0, 0.0);        // controlled DOF, BEFORE setup()
    M.setup();                          // no external forces at all

    fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain> nl{&M};
    nl.solve_incremental(5, 4, fall_n::DisplacementControl{1, 0, target_disp_m});
    return node_ux(M, 1);
}

int main(int argc, char** argv) {
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    {
        const double small_load = 0.02;   // 20 MN → 20 MPa on the 1 m² face

        const double u_ss = pull_cube<continuum::SmallStrain>(small_load);
        const double u_tl = pull_cube<continuum::TotalLagrangian>(small_load);

        // Expect u ≈ 1e-4 m and agreement to better than 0.1 % — geometric
        // nonlinearity is O(ε²) at ε = 1e-4.
        std::cout << "SmallStrain      u_x = " << u_ss << " m\n"
                  << "TotalLagrangian  u_x = " << u_tl << " m\n";

        const double u_dc = push_cube(0.005);   // 5 mm pushover
        std::cout << "DisplacementControl u_x = " << u_dc << " m\n";
    }
    PetscFinalize();
    return 0;
}
```

Every configuration axis in the cube program is one localized edit — the
`Kinematics` argument at the call site, the profile list, the control object.
Nothing else moves.

## Where to go next

- [Tutorial 3](tutorial-fiber-sections.md) builds the reinforced-concrete
  fiber section that turns the elastic beam of Step 2 into a hysteretic
  member — same `TimoshenkoBeamN`, same quadrature axis, richer section.
- The [extending-analysis guide](../guides/extending-analysis.md) covers the
  same four seams from the extender's side, including custom cyclic control
  protocols and the observer callback.
- [ADR 0001](../adr/0001-concepts-over-inheritance.md) and
  [ADR 0007](../adr/0007-local-solver-configuration.md) record *why*
  concepts-over-inheritance and profile-as-data were chosen.
- The [solvers page](../solvers.md) documents the full profile vocabulary,
  and the testing notes for
  [analysis and solvers](../testing/analysis-solvers.md) and the
  [audit catalogs](../testing/catalogs.md) show how every claim in this
  tutorial is pinned by a regression test.
