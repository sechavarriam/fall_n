# Tutorial 3 — Fiber sections for reinforced concrete

In this tutorial you will build a reinforced-concrete cross-section out of *fibers* — small sub-areas, each carrying an independent uniaxial material with its own cyclic history — and use it to run a nonlinear frame analysis. You will

- construct the two uniaxial laws that dominate RC behaviour, `KentParkConcrete` (confined and unconfined) and `MenegottoPintoSteel`, with realistic parameter values,
- compose a section from concrete patches and rebar layers, first by hand through `FiberSectionFactory.hh` and then with the one-call builders in `RCSectionBuilder.hh`,
- run a moment–curvature analysis and a small cyclic push directly on the section,
- attach the section to a Timoshenko beam element inside a `Model` and solve an incremental cantilever push with SNES,
- read back section force resultants and per-fiber stress–strain state.

::: note
This tutorial mirrors compiled, passing tests you can read alongside:
`tests/test_uniaxial_fiber.cpp` (uniaxial laws, section-level moment–curvature),
`tests/test_rc_fiber_frame_nonlinear.cpp` (the cantilever push, end to end),
`tests/test_rc_section_layout.cpp` and `tests/test_seismic_infrastructure.cpp`
(the RC section builders and fiber snapshots). Every API call below appears in
one of those tests or in the headers they exercise.
:::

**Units.** The whole RC test suite works in a self-consistent MPa–metre system. Moduli and stresses are in MPa, lengths and areas in m and m². Since $1\,\text{MPa}\cdot 1\,\text{m}^2 = 1\,\text{MN}$, forces come out in MN, moments in MN·m, and curvatures in 1/m. A tip load of `-0.05` therefore means 50 kN downward.

## Step 1 — The uniaxial cyclic laws

A fiber section delegates all axial nonlinearity to uniaxial constitutive relations. Both laws used here satisfy the same `ConstitutiveRelation` concept as every material in fall_n, with `KinematicT = Strain<1>` and `ConjugateT = Stress<1>` — a fiber does not care which law it holds.

### Menegotto–Pinto steel

`MenegottoPintoSteel` implements the Menegotto–Pinto (1973) curve with the Filippou–Popov–Bertero (1983) evolution of the transition parameter $R$, which reproduces the Bauschinger effect under cycling. The constructor takes the elastic modulus, the yield stress and the hardening ratio; the curve parameters default to the standard calibration $R_0 = 20$, $c_{R1} = 18.5$, $c_{R2} = 0.15$ (see `src/materials/constitutive_models/non_lineal/MenegottoPintoSteel.hh`).

```cpp
#include "src/materials/constitutive_models/non_lineal/MenegottoPintoSteel.hh"

double Es = 200000.0;   // MPa   — elastic modulus of rebar
double fy = 420.0;      // MPa   — Grade-420 reinforcement
double bh = 0.01;       // (-)   — hardening ratio Eh/E0, typically 0.005–0.02

MenegottoPintoSteel rebar_law(Es, fy, bh);   // R0 = 20, cR1 = 18.5, cR2 = 0.15

// Probe the virgin law at half the yield strain (εy = fy/Es = 0.0021)
Strain<1> probe;
probe.set_components(0.5 * fy / Es);

Stress<1> sigma = rebar_law.compute_response(probe);   // 210 MPa, still elastic
auto      Et    = rebar_law.tangent(probe);            // Et(0,0) == Es
```

Two calls matter and they play different roles. `compute_response`/`tangent` are `const` *trial* evaluations relative to the last committed state — the Newton solver calls them repeatedly without polluting history. `update(strain)` *commits*: it moves the reversal points, so it must be called exactly once per converged step. Reversal detection compares against the committed strain, so drive the law with modest increments (the tests use steps of about one yield strain, `tests/test_uniaxial_fiber.cpp`, tests 3–4).

### Kent–Park concrete

`KentParkConcrete` uses the parabolic ascending branch to $-f'_c$ at $\varepsilon_0 = -0.002$, a linear descending branch, and a residual compression floor of $0.2\,K f'_c$. Tension is elastic up to $f_t$ (default $0.10\,f'_c$) with an abrupt cutoff, or a linear softening branch if you pass a `KentParkConcreteTensionConfig`. Compression unloads along a secant to the plastic strain and leaves zero stress between that strain and the origin. An open crack unloads and reloads along the chord to the origin and recovers no stress it has shed. The initial modulus is derived from the parabola, $E_c = 2 f'_c / |\varepsilon_0|$.

```cpp
#include "src/materials/constitutive_models/non_lineal/KentParkConcrete.hh"

double fpc = 30.0;   // MPa — cylinder strength (pass it positive)

// Unconfined cover concrete: ft defaults to 0.10·f'c, Ec = 2·30/0.002 = 30000 MPa
KentParkConcrete cover_law(fpc);

// Confined core concrete (modified Kent–Park). K = 1 + ρs·fyh/f'c raises the
// peak to K·f'c at ε0 = −0.002·K and flattens the descending branch.
double ft    = 0.10 * fpc; // MPa — tensile strength
double rho_s = 0.01;       // (-) — volumetric transverse steel ratio
double fyh   = 300.0;      // MPa — tie yield strength
double h_p   = 0.250;      // m   — core dimension between hoop centre-lines
double s_h   = 0.100;      // m   — hoop spacing (same units as h_p)

KentParkConcrete core_law(fpc, ft, rho_s, fyh, h_p, s_h);
// core_law.confinement_factor() == 1.10 → peak 33 MPa at ε = −0.0022
```

The same trial/commit protocol applies. At $\varepsilon = -0.002$ the unconfined law returns $-30$ MPa exactly, and at $\varepsilon = -0.001$ the parabola gives $-0.75\,f'_c$ — both asserted in tests 5–6 of `tests/test_uniaxial_fiber.cpp`.

**Where the modularity is.** Nothing downstream depends on these two classes. Any type satisfying `ConstitutiveRelation` over `UniaxialMaterial` — including the linear `ElasticRelation<UniaxialMaterial>` used in the elastic cross-check tests — can sit in a fiber. Writing your own uniaxial law and dropping it in requires no change to the section or the element (see the guide *Adding a material*).

## Step 2 — From laws to fibers to a section

A `Fiber` bundles a position, a tributary area and a **type-erased** `Material<UniaxialMaterial>`. The type erasure is the seam that lets one section mix steel and concrete fibers in a single `std::vector<Fiber>`:

```cpp
Material<UniaxialMaterial> steel_fiber_material{
    InelasticMaterial<MenegottoPintoSteel>{Es, fy, bh},  // constitutive site
    InelasticUpdate{}                                    // integration strategy
};
```

`InelasticMaterial<T>` is a *constitutive site* — it owns the committed internal state for one material point, so each fiber accumulates its own history. `InelasticUpdate` is the strategy that routes trial/commit calls. For a linear fiber you would swap the pair for `MaterialInstance<ElasticRelation<UniaxialMaterial>>` plus `ElasticUpdate{}`; the fiber does not change.

`src/materials/FiberSectionFactory.hh` (namespace `fall_n`) provides the discretization helpers and one-line material factories, so you rarely write the wrapper above yourself:

| Helper | What it does |
|---|---|
| `add_patch_fibers(fibers, y0, y1, ny, z0, z1, nz, role, factory)` | subdivides a rectangle into an `ny × nz` grid; one fiber per cell, centred, area $\Delta y\,\Delta z$ |
| `add_rebar_fibers(fibers, positions, area, role, factory)` | one fiber per bar at known $(y, z)$ positions |
| `make_steel_fiber_material(E, fy, b)` | Menegotto–Pinto steel, wrapped |
| `make_unconfined_concrete(fpc)` | Kent–Park, $f_t = 0.10 f'_c$ |
| `make_confined_concrete(fpc, rho_s, fyh, h', s)` | Kent–Park with confinement |
| `make_elastic_uniaxial_material(E)` | linear fiber, for parity checks |

Here is the section from the end-to-end test — 0.30 m × 0.50 m, a 4×6 concrete grid and four 20 mm corner bars with 50 mm cover to the bar centre-line:

```cpp
#include "src/materials/FiberSectionFactory.hh"
#include "src/utils/SectionProperties.hh"

double B = 0.30, H = 0.50;             // m — section width (y) and height (z)
double cover = 0.05, bar_d = 0.020;    // m
double fpc = 30.0, nu_c = 0.20;

double Ec = fall_n::concrete_initial_modulus(fpc);        // 1000·f'c = 30000 MPa
double Gc = fall_n::isotropic_shear_modulus(Ec, nu_c);    // 12500 MPa
double J  = fall_n::rectangular_torsion_constant(B, H);   // St-Venant estimate

std::vector<Fiber> fibers;
fibers.reserve(28);

fall_n::add_patch_fibers(
    fibers,
    -0.5 * B, 0.5 * B, 4,          // 4 cells across the width
    -0.5 * H, 0.5 * H, 6,          // 6 cells through the depth
    FiberSectionMaterialRole::unconfined_concrete,
    [&] { return fall_n::make_unconfined_concrete(fpc); });

const double y_bar = 0.5 * B - cover;
const double z_bar = 0.5 * H - cover;
const std::array<std::pair<double, double>, 4> bars = {{
    {-y_bar, -z_bar}, { y_bar, -z_bar},     // bottom pair
    {-y_bar,  z_bar}, { y_bar,  z_bar}      // top pair
}};

fall_n::add_rebar_fibers(
    fibers, bars, fall_n::bar_area(bar_d),  // π·d²/4 = 3.1416e-4 m² per bar
    FiberSectionMaterialRole::reinforcing_steel,
    [&] { return fall_n::make_steel_fiber_material(200000.0, 420.0, 0.01); });

FiberSection3D section(Gc, 5.0/6.0, 5.0/6.0, J, std::move(fibers));
```

The `FiberSection3D` constructor takes four scalars that fibers do **not** resolve — the shear modulus $G$, the two shear correction factors $\kappa_y = \kappa_z = 5/6$ for a rectangle, and the torsion constant $J$. Its kinematics are plane-sections-remain-plane: the strain in fiber $i$ is

$$\varepsilon_i = \varepsilon_0 - z_i\,\kappa_y + y_i\,\kappa_z$$

so a positive $\kappa_y$ stretches the bottom fibers ($z<0$). The generalized strain and force vectors are ordered $[\varepsilon,\ \kappa_y,\ \kappa_z,\ \gamma_y,\ \gamma_z,\ \varphi']$ and $[N,\ M_y,\ M_z,\ V_y,\ V_z,\ T]$.

::: warning
**Modelling limits — read before trusting results.** In `FiberSection.hh` the shear forces and the torque are handled by *constant elastic* stiffnesses supplied at construction, $V_y = \kappa_y G A\,\gamma_y$, $V_z = \kappa_z G A\,\gamma_z$, $T = GJ\,\varphi'$, and the corresponding tangent entries $D_{33}$, $D_{44}$, $D_{55}$ never change. Shear and torsion are therefore linear elastic and fully **uncoupled** from fiber yielding — no shear strength degradation, no shear–flexure interaction. Also inherent to the formulation are perfect bond (no bar slip) and plane sections (no warping). The $E_c = 1000\,f'_c$ used for the shear stiffness in the builders is a deliberate rough estimate, acceptable because flexural response is fiber-governed. Use these sections for flexure-dominated members.
:::

## Step 3 — The one-call RC builders

For standard rectangular members the user-facing entry is `src/materials/RCSectionBuilder.hh` (namespace `fall_n`), a set of free functions that return a `Material<TimoshenkoBeam3D>` ready to hand to a beam element:

- `make_rc_column_section(RCColumnSpec)` — 4 unconfined cover patches + 1 confined core + **8** bars (corners plus mid-faces). With the default mesh this is 92 fibers, a count locked in by `tests/test_rc_section_layout.cpp`.
- `make_rc_rect_column_section(RCRectColumnSpec)` — same idea with **12** bars.
- `make_rc_beam_section(RCBeamSpec)` — all-unconfined patches + **6** bars (3 top, 3 bottom), for beams whose ties do not provide reliable confinement.
- `*_elasticized` variants — identical geometry with linear fibers, for parity checks against elastic frame models.

`RCColumnSpec` uses designated initializers; the exact call below is taken from `tests/test_seismic_infrastructure.cpp`:

```cpp
#include "src/materials/RCSectionBuilder.hh"

auto column_section = fall_n::make_rc_column_section({
    .b = 0.30, .h = 0.30,          // m   — width (y) and depth (z)
    .cover = 0.03,                 // m   — face to bar centre-line, also cover-patch depth
    .bar_diameter = 0.016,         // m   — 8 φ16 longitudinal bars
    .tie_spacing = 0.10,           // m   — hoop spacing (drives confinement)
    .fpc = 25.0, .nu = 0.2,        // MPa, (-)
    .steel_E = 200000.0, .steel_fy = 420.0, .steel_b = 0.01,
    .tie_fy = 420.0,               // MPa — hoop steel
});   // → Material<TimoshenkoBeam3D>, 92 fibers
```

Fields you did not set keep engineering defaults declared in `RCSectionLayout.hh`/`RCSectionBuilder.hh` — `rho_s = 0.015`, $\kappa_y = \kappa_z = 5/6$, tensile strength ratio `concrete_ft_ratio = 0.10`, no tension softening, and the canonical fiber mesh (swap in `coarse_`, `fine_` or `ultra_fine_rc_column_section_mesh()` via `.section_mesh` to change resolution without touching anything else). Internally the builder does exactly what Step 2 did by hand — computes $G$ and $J$, meshes cover and core patches with `add_patch_fibers`, places bars with `add_rebar_fibers` using `make_confined_concrete` for the core — so the two routes are interchangeable, and the manual route remains available for nonstandard layouts (circular columns, walls, jacketed sections).

## Step 4 — Moment–curvature and a cyclic push at the section level

`FiberSection3D` itself satisfies `InelasticConstitutiveRelation`, so you can drive it directly — no mesh, no solver — which is the cheapest way to check a design. This mirrors tests 14 and 16 of `tests/test_uniaxial_fiber.cpp`, including the update-per-step commit protocol:

```cpp
// Tangent at the origin: the elastic section constants, assembled from fibers
BeamGeneralizedStrain<6, 3> zero;
auto D0 = section.tangent(zero);
// D0(0,0) ≈ Ec·Ac + Es·As   — EA in MN     (asserted within 5% in test 16)
// D0(1,1) ≈ E·Iy in MN·m²,  D0(3,3) = κy·G·A,  D0(5,5) = G·J

// Monotonic + reversed curvature history about the local y axis
std::vector<std::pair<double, double>> mk_curve;   // (κ_y [1/m], M_y [MN·m])

auto drive_to = [&](double k_start, double k_end, int n_steps) {
    for (int i = 1; i <= n_steps; ++i) {
        const double k = k_start + (k_end - k_start) * i / n_steps;

        BeamGeneralizedStrain<6, 3> e;   // zero-initialized
        e[1] = k;                        // κ_y; e[0] would add an axial load

        auto forces = section.compute_response(e);   // trial evaluation
        mk_curve.emplace_back(k, forces[1]);          // M_y

        section.update(e);               // commit every fiber's history
    }
};

drive_to( 0.00,  0.02, 20);   // virgin loading
drive_to( 0.02, -0.02, 40);   // reversal: crack closure + Bauschinger
drive_to(-0.02,  0.02, 40);   // reload: the hysteresis loop closes
```

Physical anchors for the 0.30 × 0.50 section of Step 2. The bottom face cracks near $\kappa \approx 4\times10^{-4}$ 1/m ($f_t/E_c$ over 0.25 m). The tension bars at $z = -0.20$ m reach $\varepsilon_y = 0.0021$ near $\kappa \approx 0.0105$ 1/m, where the curve visibly flattens. At the peak of the cycle, $\kappa = 0.02$ 1/m, the extreme concrete fiber is at $-0.005$ (2.5× the strain at peak stress, well down the descending branch) and the bars at 1.9 $\varepsilon_y$. On the reversed branch the Menegotto–Pinto fibers soften early (Bauschinger) and the Kent–Park fibers traverse the reclosure bridge before picking up compression again — both behaviours are asserted at the material level in tests 3 and 7b–7d.

To read section-level diagnostics after any evaluation, use the aggregate state:

```cpp
const FiberSectionState& s = section.internal_state();
// s.num_fibers, s.max_fiber_strain, s.min_fiber_strain,
// s.axial_force [MN], s.moment_y, s.moment_z [MN·m]
```

## Step 5 — The section in a beam, in a model

The section plugs into the beam pipeline without any element modification. Wrapped once more — this time over the *beam* policy — it becomes the constitutive relation of a section station:

```cpp
Material<TimoshenkoBeam3D> section_material{
    InelasticMaterial<FiberSection3D>{std::move(section)},
    InelasticUpdate{}
};
```

Note the recursion: `FiberSection3D` is to `TimoshenkoBeam3D` exactly what `MenegottoPintoSteel` is to `UniaxialMaterial` — a constitutive relation over a policy, wrapped in a type-erased `Material<>`. The element only sees `Material<TimoshenkoBeam3D>`, so a fiber section, a linear `TimoshenkoBeamMaterial3D`, or an FE² homogenized section are interchangeable at this seam.

The rest is a standard nonlinear model, taken from `tests/test_rc_fiber_frame_nonlinear.cpp` — a 4 m cantilever along $x$, clamped at $x=0$, with 50 kN applied downward at the tip:

```cpp
constexpr std::size_t NDOF = 6;

using BeamElem         = BeamElement<TimoshenkoBeam3D, 3>;   // 2-node, 3D
using StructuralPolicy = SingleElementPolicy<StructuralElement>;
using FrameModel       = Model<TimoshenkoBeam3D, continuum::SmallStrain,
                               NDOF, StructuralPolicy>;

Domain<3> domain;
domain.add_node(0, 0.0, 0.0, 0.0);
domain.add_node(1, 4.0, 0.0, 0.0);            // L = 4 m

PetscInt conn[2] = {0, 1};
auto& geom = domain.make_element<LagrangeElement<3, 2>>(
    GaussLegendreCellIntegrator<2>{}, 0, conn);
geom.set_physical_group("RCBeam");
domain.assemble_sieve();

StructuralPolicy::container_type elements;
elements.emplace_back(BeamElem{&geom, section_material});

FrameModel model{domain, std::move(elements)};
model.fix(bc::OnPlane{.axis = 0, .at = 0.0});                // clamp the x = 0 plane
model.setup();
model.apply_node_force(1, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0);   // 0.05 MN = 50 kN down

fall_n::NonlinearAnalysis<TimoshenkoBeam3D, continuum::SmallStrain,
                          NDOF, StructuralPolicy> solver{&model};
const bool ok = solver.solve_incremental(8, 4);
```

`solve_incremental(8, 4)` ramps the load factor from 0 to 1 in 8 equal steps under the default `LoadControl`, bisecting a diverged step up to 4 times before giving up. Each converged step commits the fiber histories element-wide (`commit_material_state`), which is what makes the analysis genuinely path-dependent. The SNES/KSP behaviour is configured through ordinary PETSc options set before the model is built (the test uses `newtonls` with backtracking line search and a direct LU solve — see the complete listing).

**What can be swapped here.** The control scheme (`DisplacementControl`, or any callable via `make_control`) is a third argument to `solve_incremental`. The kinematic policy is a template argument — `BeamElement<TimoshenkoBeam3D, 3, beam::Corotational>` gives geometric nonlinearity with the *same* section material (that exact combination is test-covered in `tests/test_seismic_infrastructure.cpp`). And the element itself is replaceable: `TimoshenkoBeamN<N>` — an N-node beam with MITC-style reduced shear interpolation to avoid locking — has the constructor `TimoshenkoBeamN(ElementGeometry<3>*, Material<TimoshenkoBeam3D>)` and accepts this section material unchanged, provided the geometry carries $N-1$ quadrature stations.

For a sanity anchor before running: with the uncracked $E_c I_y = 30000 \times 3.125\times10^{-3} = 93.75$ MN·m², the elastic tip deflection is $PL^3/3EI + PL/\kappa GA \approx 11.5$ mm. The root sections crack almost immediately ($M_{cr} \approx 0.04$ MN·m against a sampled moment of 0.1–0.16 MN·m at the Gauss stations), so expect the converged displacement to exceed that estimate. The test asserts convergence and a finite, negative tip $u_z$.

## Step 6 — Reading section forces and fiber histories

The tip displacement comes straight from the model's PETSc state vector, indexed through the node's DOF map:

```cpp
double tip_uz(const FrameModel& model, std::size_t node_id) {
    const auto& node = model.get_domain().node(node_id);
    const auto dofs = node.dof_index();          // [ux, uy, uz, θx, θy, θz]

    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.state_vector(), &values);
    const double uz = values[dofs[2]];
    VecRestoreArrayRead(model.state_vector(), &values);
    return uz;
}
```

For the constitutive state, every structural element exposes one `SectionConstitutiveSnapshot` per Gauss station through the type-erased `StructuralElement`. When the section is fiber-resolved, the snapshot carries a span of `FiberSectionSample` records — position, area, role, and the axial strain, stress and tangent of each fiber, all evaluated at the generalized strain **committed at the last converged step**:

```cpp
const auto& element   = model.elements().front();     // StructuralElement
const auto  snapshots = element.section_snapshots();  // one per Gauss station

for (const auto& fs : snapshots.front().fibers) {
    // fs.fiber_index, fs.y, fs.z [m], fs.area [m²]
    // fs.material_role — unconfined_concrete / confined_concrete / reinforcing_steel
    // fs.strain_xx [-], fs.stress_xx [MPa], fs.tangent_xx [MPa]
    if (is_reinforcing_steel(fs.material_role) && std::abs(fs.strain_xx) > 0.0021)
        std::cout << "yielded bar at (y=" << fs.y << ", z=" << fs.z << ")\n";
}
```

The samples reconstruct the resultants by the same quadrature the section uses internally — $N = \sum \sigma_i A_i$ and $M_y = \sum \sigma_i(-z_i)A_i$ — which is exactly how the validation drivers in `src/validation/ReducedRCColumnSectionBaseline.cpp` build their per-fiber CSV histories. Calling this inside an observer after each converged step gives you full fiber stress–strain hysteresis over the analysis. If you hold the concrete element type instead of the erased wrapper, `beam.sections()[gp].section_snapshot()` gives the same record per station.

## Complete listing

The assembled program, mirroring `tests/test_rc_fiber_frame_nonlinear.cpp` with the fiber mesh built through the library factories. Compile against the `fall_n::multiscale_api` target as described in the installation page.

```cpp
// rc_fiber_cantilever.cpp — Tutorial 3
// RC fiber section (Kent-Park + Menegotto-Pinto) in a Timoshenko cantilever.
// Units: MPa, m  →  MN, MN·m.

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <utility>
#include <vector>

#include "header_files.hh"
#include "src/materials/FiberSectionFactory.hh"

namespace {

constexpr std::size_t NDOF = 6;

using BeamElem         = BeamElement<TimoshenkoBeam3D, 3>;
using StructuralPolicy = SingleElementPolicy<StructuralElement>;
using FrameModel       = Model<TimoshenkoBeam3D, continuum::SmallStrain,
                               NDOF, StructuralPolicy>;

// ── Section: 0.30 m × 0.50 m, 4 φ20 corner bars, 50 mm cover ──────────
constexpr double B_SEC  = 0.30;      // m
constexpr double H_SEC  = 0.50;      // m
constexpr double COVER  = 0.05;      // m, face to bar centre-line
constexpr double BAR_D  = 0.020;     // m
constexpr double LENGTH = 4.0;       // m

constexpr double FPC   = 30.0;       // MPa
constexpr double NU_C  = 0.20;
constexpr double ES    = 200000.0;   // MPa
constexpr double FY    = 420.0;      // MPa
constexpr double BH    = 0.01;
constexpr double KAPPA = 5.0 / 6.0;

Material<TimoshenkoBeam3D> make_rc_section_material() {
    const double Ec = fall_n::concrete_initial_modulus(FPC);      // 1000·f'c
    const double Gc = fall_n::isotropic_shear_modulus(Ec, NU_C);
    const double J  = fall_n::rectangular_torsion_constant(B_SEC, H_SEC);

    std::vector<Fiber> fibers;
    fibers.reserve(28);

    fall_n::add_patch_fibers(
        fibers,
        -0.5 * B_SEC, 0.5 * B_SEC, 4,
        -0.5 * H_SEC, 0.5 * H_SEC, 6,
        FiberSectionMaterialRole::unconfined_concrete,
        [] { return fall_n::make_unconfined_concrete(FPC); });

    const double y_bar = 0.5 * B_SEC - COVER;
    const double z_bar = 0.5 * H_SEC - COVER;
    const std::array<std::pair<double, double>, 4> bars = {{
        {-y_bar, -z_bar}, { y_bar, -z_bar},
        {-y_bar,  z_bar}, { y_bar,  z_bar}
    }};

    fall_n::add_rebar_fibers(
        fibers, bars, fall_n::bar_area(BAR_D),
        FiberSectionMaterialRole::reinforcing_steel,
        [] { return fall_n::make_steel_fiber_material(ES, FY, BH); });

    FiberSection3D section(Gc, KAPPA, KAPPA, J, std::move(fibers));

    return Material<TimoshenkoBeam3D>{
        InelasticMaterial<FiberSection3D>{std::move(section)},
        InelasticUpdate{}
    };
}

double tip_uz(const FrameModel& model, std::size_t node_id) {
    const auto& node = model.get_domain().node(node_id);
    const auto dofs = node.dof_index();

    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.state_vector(), &values);
    const double uz = values[dofs[2]];
    VecRestoreArrayRead(model.state_vector(), &values);
    return uz;
}

} // namespace

int main(int argc, char** argv) {
    PetscInitialize(&argc, &argv, nullptr, nullptr);

    PetscOptionsSetValue(nullptr, "-ksp_type", "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type", "lu");
    PetscOptionsSetValue(nullptr, "-snes_type", "newtonls");
    PetscOptionsSetValue(nullptr, "-snes_linesearch_type", "bt");
    PetscOptionsSetValue(nullptr, "-snes_rtol", "1e-8");
    PetscOptionsSetValue(nullptr, "-snes_atol", "1e-9");
    PetscOptionsSetValue(nullptr, "-snes_max_it", "40");

    {   // scope so PETSc objects die before PetscFinalize
        Domain<3> domain;
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, LENGTH, 0.0, 0.0);

        PetscInt conn[2] = {0, 1};
        auto& geom = domain.make_element<LagrangeElement<3, 2>>(
            GaussLegendreCellIntegrator<2>{}, 0, conn);
        geom.set_physical_group("RCBeam");
        domain.assemble_sieve();

        StructuralPolicy::container_type elements;
        elements.emplace_back(BeamElem{&geom, make_rc_section_material()});

        FrameModel model{domain, std::move(elements)};
        model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
        model.setup();
        model.apply_node_force(1, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0);  // 50 kN down

        fall_n::NonlinearAnalysis<TimoshenkoBeam3D, continuum::SmallStrain,
                                  NDOF, StructuralPolicy> solver{&model};
        const bool ok = solver.solve_incremental(8, 4);

        std::cout << "Converged: " << std::boolalpha << ok << "\n";
        std::cout << "Tip uz [m]: " << tip_uz(model, 1) << "\n";

        // Fiber-resolved state at the first Gauss station, committed strain
        const auto snapshots = model.elements().front().section_snapshots();
        for (const auto& fs : snapshots.front().fibers) {
            std::cout << to_string(fs.material_role)
                      << "  y=" << fs.y << "  z=" << fs.z
                      << "  eps=" << fs.strain_xx
                      << "  sig=" << fs.stress_xx << " MPa\n";
        }
    }

    PetscFinalize();
    return 0;
}
```

## Where to go next

- [Tutorial 4 — one model, four axes of variation](tutorial-modularity.md) exercises the swaps hinted at here — quadrature, kinematic policy, solver profile and control scheme — on a single model.
- [Adding a material](../guides/adding-a-material.md) shows how to write your own `ConstitutiveRelation`; a uniaxial one drops straight into a `Fiber`.
- The [materials](../materials.md) and [solvers](../solvers.md) pages document the full catalog of constitutive relations and the incremental control schemes.
- The testing notes on [concrete materials](../testing/materials-concrete.md) explain what each Kent–Park and Menegotto–Pinto test pins down, useful when calibrating parameters.
- For section-level validation against external tools, read the reduced RC column baselines under `src/validation/` — they drive the same `FiberSection3D` through axial-force-controlled moment–curvature runs and dump per-fiber CSV histories.
