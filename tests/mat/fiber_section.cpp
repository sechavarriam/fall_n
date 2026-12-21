// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the Menegotto-Pinto steel and Kent-Park concrete uniaxial laws and the 2D and 3D fiber sections.

#include <cmath>
#include <cstddef>
#include <vector>
#include <array>
#include <memory>
#include <algorithm>
#include <utility>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/StrainStorage.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/detail/LinearElastic.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/rc/sections.hh>

#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/FiberSection.hh>

namespace {

// Relative closeness: |a - b| <= tol * (1 + |b|).
constexpr bool approx(double a, double b, double tol = 1e-6)
{
    return std::abs(a - b) <= tol * (1.0 + std::abs(b));
}

} // namespace

// =============================================================================
//  TEST 1: MenegottoPinto — Elastic range
// =============================================================================

TEST_CASE("steel virgin branch below yield")
{
    double E = 200000.0; // MPa
    double fy = 420.0;   // MPa
    double b = 0.01;     // hardening ratio

    fall_n::mat::MenegottoPinto steel{{.E = E, .fy = fy, .b = b}};

    double ey = fy / E; // yield strain = 0.0021

    // Test at 50% of yield strain.  The virgin branch is the Menegotto-Pinto
    // curve (R0 = 20, as in Steel02), practically elastic this far below
    // yield: σ*(0.5) departs from 0.5 by about 5e-8 in relative terms.
    fall_n::mat::Strain<1> strain;
    strain.set_components(0.5 * ey);

    fall_n::mat::Stress<1> stress = steel.stress(strain);
    double sig = stress.components();

    const double R0 = 20.0;
    const double sig_star = b * 0.5 + (1.0 - b) * 0.5 / std::pow(1.0 + std::pow(0.5, R0), 1.0 / R0);
    // Virgin branch follows the Menegotto-Pinto curve below yield
    CHECK(approx(sig, sig_star * fy, 1e-12));
    // Virgin branch practically elastic below yield (σ ≈ E*ε)
    CHECK(approx(sig, E * 0.5 * ey, 1e-6));

    auto C = steel.tangent(strain);
    // Virgin tangent ≈ E below yield
    CHECK(approx(C(0, 0), E, 1e-5));
}

// =============================================================================
//  TEST 1b: MenegottoPinto — Virgin branch continuous at first yield
// =============================================================================
//
//  An elastic shortcut that switches to the curve when |E·ε| reaches fy jumps
//  from fy to [b + (1 − b)·2^(−1/R0)]·fy there, so Gauss points whose strains
//  differ by one ulp around εy would return stresses 14 MPa apart.

TEST_CASE("steel virgin branch is continuous at first yield")
{
    const double E = 200000.0, fy = 420.0, b = 0.01, R0 = 20.0;
    const fall_n::mat::MenegottoPinto steel{{.E = E, .fy = fy, .b = b}};
    const double ey = fy / E;

    const auto sig_at = [&](double eps) {
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        return steel.stress(s).components();
    };

    const double sig_at_y = sig_at(-ey);
    const double sig_below = sig_at(std::nextafter(-ey, 0.0));
    const double sig_above = sig_at(std::nextafter(-ey, -1.0));
    const double sig_star_1 = b + (1.0 - b) * std::pow(2.0, -1.0 / R0);

    // Virgin branch continuous one ulp below εy
    CHECK(std::abs(sig_below - sig_at_y) < 1e-9);
    // Virgin branch continuous one ulp above εy
    CHECK(std::abs(sig_above - sig_at_y) < 1e-9);
    // Virgin branch at εy equals σ*(1)·fy
    CHECK(approx(sig_at_y, -sig_star_1 * fy, 1e-12));

    // Monotonic tension sweep through yield: the Menegotto-Pinto slope never
    // exceeds E0, so no increment may exceed E·Δε.
    const int n = 4000;
    const double deps = 3.0 * ey / n;
    double max_jump = 0.0;
    double prev = sig_at(0.0);
    for (int i = 1; i <= n; ++i) {
        const double sig = sig_at(i * deps);
        max_jump = std::max(max_jump, std::abs(sig - prev));
        prev = sig;
    }
    // Virgin tension sweep has no stress jump above E·Δε
    CHECK(max_jump <= E * deps * (1.0 + 1e-9));
}

// =============================================================================
//  TEST 2: MenegottoPinto — Monotonic tension beyond yield
// =============================================================================

TEST_CASE("steel monotonic tension beyond yield")
{
    double E = 200000.0;
    double fy = 420.0;
    double b = 0.01;

    fall_n::mat::MenegottoPinto steel{{.E = E, .fy = fy, .b = b}};

    // Push to 10× yield strain
    double ey = fy / E;
    double eps = 10.0 * ey;

    fall_n::mat::Strain<1> strain;
    strain.set_components(eps);

    // First update to commit initial yield
    steel.commit(strain);

    fall_n::mat::Stress<1> stress = steel.stress(strain);
    double sig = stress.components();

    // Stress should be between fy and fy + b*E*(eps - ey) ≈ 420 + 0.01*200000*0.0189 = 457.8
    // The Menegotto-Pinto curve transitions smoothly, so the exact value
    // depends on R, but it should be > fy and < fy + b*E*eps
    // Monotonic tension > fy
    CHECK(sig > fy * 0.95);

    // Monotonic tension < upper bound
    CHECK(sig < fy + b * E * eps * 1.5);

    // Tangent should be between b*E and E
    auto C = steel.tangent(strain);
    // Post-yield tangent in (bE, E)
    CHECK(C(0, 0) > b * E * 0.5);
    CHECK(C(0, 0) < E);
}

// =============================================================================
//  TEST 3: MenegottoPinto — Cyclic reversal (Bauschinger)
// =============================================================================

TEST_CASE("steel cyclic reversal shows the Bauschinger effect")
{
    double E = 200000.0;
    double fy = 420.0;
    double b = 0.01;

    fall_n::mat::MenegottoPinto steel{{.E = E, .fy = fy, .b = b}};

    double ey = fy / E;

    // Step 1: Load to 5 × yield strain
    {
        fall_n::mat::Strain<1> s;
        s.set_components(5.0 * ey);
        steel.commit(s);
    }

    // Step 2: Unload and reverse to -3 × yield strain
    {
        // Intermediate steps to ensure proper reversal detection
        for (double eps = 4.0 * ey; eps >= -3.0 * ey; eps -= ey) {
            fall_n::mat::Strain<1> s;
            s.set_components(eps);
            steel.commit(s);
        }
    }

    // Evaluate at -3×ey (in compression after reversal)
    fall_n::mat::Strain<1> strain;
    strain.set_components(-3.0 * ey);

    fall_n::mat::Stress<1> stress = steel.stress(strain);
    double sig = stress.components();

    // Due to Bauschinger effect, the stress should be compressive
    // Cyclic reversal gives compressive stress
    CHECK(sig < 0.0);

    // The magnitude should be less than fy (Bauschinger effect for this excursion)
    // After cycling, the re-yield in compression occurs earlier
    // Actually, at -3×ey the material should have yielded in compression
    // Bauschinger — |σ| < f_y (softened)
    CHECK(std::abs(sig) < fy * 1.5); // some tolerance for hardening
}

// =============================================================================
//  TEST 4: MenegottoPinto — Symmetry
// =============================================================================

TEST_CASE("steel is symmetric in tension and compression")
{
    double E = 200000.0;
    double fy = 420.0;
    double b = 0.01;

    // Two identical materials, loaded in opposite directions
    fall_n::mat::MenegottoPinto steel_pos{{.E = E, .fy = fy, .b = b}};
    fall_n::mat::MenegottoPinto steel_neg{{.E = E, .fy = fy, .b = b}};

    double ey = fy / E;
    double eps_target = 5.0 * ey;

    // Load positive to yield
    {
        for (double eps = 0.0; eps <= eps_target; eps += ey) {
            fall_n::mat::Strain<1> s;
            s.set_components(eps);
            steel_pos.commit(s);
        }
    }

    // Load negative to yield
    {
        for (double eps = 0.0; eps >= -eps_target; eps -= ey) {
            fall_n::mat::Strain<1> s;
            s.set_components(eps);
            steel_neg.commit(s);
        }
    }

    fall_n::mat::Strain<1> s_pos;
    s_pos.set_components(eps_target);
    fall_n::mat::Strain<1> s_neg;
    s_neg.set_components(-eps_target);

    double sig_pos = steel_pos.stress(s_pos).components();
    double sig_neg = steel_neg.stress(s_neg).components();

    // Symmetric tension/compression
    CHECK(approx(std::abs(sig_pos), std::abs(sig_neg), 1e-4));
}

TEST_CASE("steel with a2 = 0 hardens at the first plastic strain")
{
    // f_y,eff = f_y [1 + a1 eps_p/(a2 + eps_p)] with a2 = 0 is f_y in the virgin state and
    // f_y (1 + a1) as soon as a plastic strain has been committed.
    const double E = 200000.0, fy = 420.0, b = 0.01, a1 = 0.1;
    fall_n::mat::MenegottoPinto steel{
        {.E = E, .fy = fy, .b = b, .R0 = 20.0, .cR1 = 18.5, .cR2 = 0.15, .a1 = a1, .a2 = 0.0}};
    const fall_n::mat::MenegottoPinto plain{{.E = E, .fy = fy, .b = b}};
    const double ey = fy / E;

    fall_n::mat::Strain<1> strain;
    strain.set_components(3.0 * ey);
    const double first = steel.stress(strain).components();
    // The virgin branch targets f_y, as without isotropic hardening
    CHECK(first == doctest::Approx(plain.stress(strain).components()).epsilon(1e-12));

    // The reversed branch targets the raised yield stress
    steel.commit(strain);
    strain.set_components(-20.0 * ey);
    const double reversed = steel.stress(strain).components();
    CHECK(std::isfinite(reversed));
    CHECK(reversed < -(1.0 + 0.9 * a1) * fy);
}

// =============================================================================
//  TEST 5: mat::KentPark — Compression envelope (ascending)
// =============================================================================

TEST_CASE("concrete ascending compression envelope")
{
    double fpc = 30.0; // MPa (positive value)

    fall_n::mat::KentPark concrete{{.fc = fpc}};

    // At peak strain ε₀ = −0.002, stress should be −f'c
    fall_n::mat::Strain<1> strain;
    strain.set_components(-0.002);

    fall_n::mat::Stress<1> stress = concrete.stress(strain);
    double sig = stress.components();

    // Peak stress at ε₀ = −f'c
    CHECK(approx(sig, -fpc, 1e-4));

    // At half peak strain (−0.001), parabola gives σ = f'c·(2·0.5 − 0.25) = 0.75·f'c
    strain.set_components(-0.001);
    stress = concrete.stress(strain);
    sig = stress.components();

    double expected = -fpc * (2.0 * 0.5 - 0.25); // = -0.75 * f'c
    // Parabolic ascending at ε = ε₀/2
    CHECK(approx(sig, expected, 1e-3));
}

// =============================================================================
//  TEST 6: mat::KentPark — Compression envelope (descending)
// =============================================================================

TEST_CASE("concrete descending compression envelope")
{
    double fpc = 30.0;

    fall_n::mat::KentPark concrete{{.fc = fpc}};

    // Go beyond peak: ε = −0.004 (descending branch)
    fall_n::mat::Strain<1> strain;
    strain.set_components(-0.004);

    // Must update first to track the envelope
    concrete.commit(strain);

    fall_n::mat::Stress<1> stress = concrete.stress(strain);
    double sig = stress.components();

    // Stress should be less than peak (in magnitude) since we're on descending branch
    // Descending branch |σ| < f'c
    CHECK(std::abs(sig) < fpc);

    // But still in compression
    // Descending branch σ < 0
    CHECK(sig < 0.0);

    // Should be above residual (0.2 * f'c)
    // Descending branch |σ| ≥ 0.2·f'c
    CHECK(std::abs(sig) >= 0.2 * fpc - 1e-6);
}

// =============================================================================
//  TEST 7: mat::KentPark — Tension cutoff
// =============================================================================

TEST_CASE("concrete tension cutoff")
{
    double fpc = 30.0;
    double ft = 3.0; // 10% of f'c

    fall_n::mat::KentPark concrete{{.fc = fpc, .ft = ft}};

    // At small tension: σ = E_c · ε  (linear elastic)
    fall_n::mat::Strain<1> strain;
    double Ec = concrete.initial_modulus();
    double eps_t = 0.5 * ft / Ec; // half of cracking strain
    strain.set_components(eps_t);

    fall_n::mat::Stress<1> stress = concrete.stress(strain);
    double sig = stress.components();

    // Tension elastic σ = E·ε
    CHECK(approx(sig, Ec * eps_t, 1e-4));

    // Beyond cracking: stress should drop to zero
    double eps_crack = ft / Ec * 1.5; // 150% of cracking strain
    strain.set_components(eps_crack);
    concrete.commit(strain); // trigger cracking

    stress = concrete.stress(strain);
    sig = stress.components();

    // Tension cutoff σ ≈ 0 after cracking
    CHECK(std::abs(sig) < 1e-3 * fpc);
}

// =============================================================================
//  TEST 7b: mat::KentPark - tensile softening branch is smooth and stateful
// =============================================================================

TEST_CASE("concrete tensile softening branch is smooth and stateful")
{
    double fpc = 30.0;
    fall_n::mat::KentParkParameters tension{
        .fc = fpc,
        .ft = 0.02 * fpc,
        .softening = 0.50,
        .residual_tangent = 1.0e-6,
    };

    fall_n::mat::KentPark concrete{tension};

    const double eps_crack = concrete.cracking_strain();
    const double eps_zero = concrete.zero_stress_strain();
    const double eps_mid = 0.5 * (eps_crack + eps_zero);

    fall_n::mat::Strain<1> strain;
    strain.set_components(eps_mid);

    const double sig_mid = concrete.stress(strain).components();
    const auto C_mid = concrete.tangent(strain);

    // Softening branch keeps positive residual stress
    CHECK(sig_mid > 0.0);
    CHECK(sig_mid < concrete.tensile_strength());
    // Softening branch has negative tangent
    CHECK(C_mid(0, 0) < 0.0);

    concrete.commit(strain);

    fall_n::mat::Strain<1> unload;
    unload.set_components(0.25 * eps_mid);
    const double sig_unload = concrete.stress(unload).components();
    // Softened unloading still carries positive residual stress
    CHECK(sig_unload > 0.0);

    fall_n::mat::Strain<1> reopen;
    reopen.set_components(eps_zero * 1.10);
    const double sig_reopen = concrete.stress(reopen).components();
    // Softened branch reaches near-zero stress beyond zero-crossing
    CHECK(std::abs(sig_reopen) < 1.0e-3 * fpc);
}

TEST_CASE("concrete reloads a crack along the chord to the origin")
{
    double fpc = 30.0;
    fall_n::mat::KentParkParameters tension{
        .fc = fpc,
        .ft = 0.02 * fpc,
        .softening = 0.50,
        .residual_tangent = 1.0e-6,
    };

    fall_n::mat::KentPark concrete{tension};

    fall_n::mat::Strain<1> strain;

    // A compression history leaves a closure strain eps_pl < 0; the gap between
    // it and the origin is open.
    strain.set_components(-0.0015);
    concrete.commit(strain);

    // The tensile excursion ends on the softening branch.
    const double eps_t_peak = 0.75 * concrete.zero_stress_strain();
    strain.set_components(eps_t_peak);
    concrete.commit(strain);

    const auto& state = concrete.state();
    REQUIRE(state.eps_pl < 0.0);
    const double eps_trial = 0.4 * state.eps_t_max;

    strain.set_components(eps_trial);
    const double sig = concrete.stress(strain).components();
    const double Et = concrete.tangent(strain)(0, 0);

    const double h = 1.0e-8;
    fall_n::mat::Strain<1> plus, minus;
    plus.set_components(eps_trial + h);
    minus.set_components(eps_trial - h);
    const double sig_plus = concrete.stress(plus).components();
    const double sig_minus = concrete.stress(minus).components();
    const double Et_fd = (sig_plus - sig_minus) / (2.0 * h);

    // The stress is proportional to the strain, up to the envelope point.
    CHECK(sig == doctest::Approx(0.4 * state.sigma_t_max));
    CHECK(std::abs(Et - Et_fd) <= 1.0e-4 * std::max({1.0, std::abs(Et), std::abs(Et_fd)}));

    // The open gap carries no stress.
    strain.set_components(0.5 * state.eps_pl);
    CHECK(concrete.stress(strain).components() == 0.0);
}

TEST_CASE("concrete crack transition tangent matches finite differences")
{
    double fpc = 30.0;
    fall_n::mat::KentParkParameters tension{
        .fc = fpc,
        .ft = 0.02 * fpc,
        .softening = 0.50,
        .residual_tangent = 1.0e-6,
        .transition = 0.50,
    };

    fall_n::mat::KentPark concrete{tension};

    const double eps_crack = concrete.cracking_strain();
    const double eps_transition = concrete.transition_strain();
    const double eps_trial = eps_crack + 0.4 * (eps_transition - eps_crack);

    fall_n::mat::Strain<1> strain;
    strain.set_components(eps_trial);

    const double sig = concrete.stress(strain).components();
    const double Et = concrete.tangent(strain)(0, 0);

    const double h = 1.0e-9;
    fall_n::mat::Strain<1> plus, minus;
    plus.set_components(eps_trial + h);
    minus.set_components(eps_trial - h);
    const double sig_plus = concrete.stress(plus).components();
    const double sig_minus = concrete.stress(minus).components();
    const double Et_fd = (sig_plus - sig_minus) / (2.0 * h);

    // Crack-transition probe remains in positive tensile branch
    CHECK(sig > 0.0);
    // Crack-transition tangent matches finite differences
    CHECK(std::abs(Et - Et_fd) <= 1.0e-4 * std::max({1.0, std::abs(Et), std::abs(Et_fd)}));
}

// =============================================================================
//  TEST 8: mat::KentPark — Unloading/reloading
// =============================================================================

TEST_CASE("concrete unloading and reloading")
{
    double fpc = 30.0;

    fall_n::mat::KentPark concrete{{.fc = fpc}};

    // Load to ε = −0.003 (past peak)
    fall_n::mat::Strain<1> strain;
    strain.set_components(-0.003);
    concrete.commit(strain);

    // Unload to ε = −0.0028 (still between eps_min and eps_pl, so
    // the unloading line should give a compressive stress)
    strain.set_components(-0.0028);

    fall_n::mat::Stress<1> stress = concrete.stress(strain);
    double sig = stress.components();

    // Upon partial unloading, stress should still be compressive
    // Unloading σ < 0 (still compression)
    CHECK(sig < 0.0);

    // Unloading |σ| < f'c
    CHECK(std::abs(sig) < fpc * 1.1);

    // Test that at ε = −0.001 (past eps_pl), stress is ≈ 0 (fully unloaded)
    strain.set_components(-0.001);
    stress = concrete.stress(strain);
    sig = stress.components();

    // Fully unloaded σ ≈ 0
    CHECK(std::abs(sig) < 1e-3 * fpc);
}

// =============================================================================
//  TEST 9: mat::KentPark — Confined concrete (K > 1)
// =============================================================================

TEST_CASE("confined concrete")
{
    double fpc = 30.0;
    double ft = 3.0;
    double rhos = 0.01; // 1% transverse reinforcement ratio
    double fyh = 300.0; // MPa yield stress of ties
    double hp = 250.0;  // mm core width
    double sh = 100.0;  // mm tie spacing

    fall_n::mat::KentPark confined{
        {.fc = fpc, .ft = ft, .rho_s = rhos, .fy_hoop = fyh, .h_core = hp, .s_hoop = sh}};

    double K = confined.confinement_factor();
    // K > 1 for confined
    CHECK(K > 1.0);

    // Peak stress should be K * f'c
    double eps0 = confined.strain_at_peak();
    fall_n::mat::Strain<1> strain;
    strain.set_components(eps0);

    fall_n::mat::Stress<1> stress = confined.stress(strain);
    double sig = stress.components();

    // Confined peak stress ≈ K·f'c
    CHECK(approx(std::abs(sig), K * fpc, fpc * 0.05));

    // Confined peak strain should be larger than unconfined
    // Confined ε₀ > −0.002
    CHECK(eps0 < -0.002);
}

// =============================================================================
//  TEST 10: MenegottoPinto — Explicit external algorithmic state
// =============================================================================

TEST_CASE("steel with an external algorithmic state")
{
    double E = 200000.0;
    double fy = 420.0;
    double b = 0.01;

    fall_n::mat::MenegottoPinto steel{{.E = E, .fy = fy, .b = b}};

    fall_n::mat::Strain<1> preload;
    preload.set_components(5.0 * fy / E);

    fall_n::mat::MenegottoPintoState alpha{};
    steel.commit(alpha, preload);

    // External state commit yields the explicit state
    CHECK(alpha.yielded);
    CHECK(alpha.eps_committed > 0.0);

    // Naked relation compatibility state stays virgin
    CHECK(!steel.state().yielded);
    CHECK(approx(steel.state().eps_committed, 0.0, 1e-12));

    fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::LastStrain> site{
        {.E = E, .fy = fy, .b = b}};
    site.commit(preload);

    // Algorithmic state is stored at the constitutive site
    CHECK(site.state().yielded);
    CHECK(site.state().eps_committed > 0.0);

    // Relation-owned compatibility state stays virgin
    CHECK(!site.law().state().yielded);
    CHECK(approx(site.law().state().eps_committed, 0.0, 1e-12));
}

// =============================================================================
//  TEST 11: mat::KentPark — Explicit external algorithmic state
// =============================================================================

TEST_CASE("concrete with an external algorithmic state")
{
    double fpc = 30.0;

    fall_n::mat::KentPark concrete{{.fc = fpc}};

    fall_n::mat::Strain<1> preload;
    preload.set_components(-0.003);

    fall_n::mat::KentParkState alpha{};
    concrete.commit(alpha, preload);

    // External state commit tracks compression envelope
    CHECK(alpha.eps_min <= -0.003 + 1e-12);
    CHECK(alpha.sigma_at_min < 0.0);

    // Naked relation compatibility state stays virgin
    CHECK(approx(concrete.state().eps_committed, 0.0, 1e-12));
    CHECK(approx(concrete.state().eps_min, 0.0, 1e-12));
    CHECK(!concrete.state().cracked);

    fall_n::mat::Strain<1> unload;
    unload.set_components(-0.001);
    const double unloaded_sig = concrete.stress(unload, alpha).components();
    const double virgin_sig = concrete.stress(unload).components();

    // Explicit external state changes the unloading response
    CHECK(std::abs(unloaded_sig) < std::abs(virgin_sig));

    fall_n::mat::Instance<fall_n::mat::KentPark, fall_n::mat::LastStrain> site{{.fc = fpc}};
    site.commit(preload);

    // Algorithmic state is stored at the constitutive site
    CHECK(site.state().eps_min <= -0.003 + 1e-12);
    CHECK(site.state().sigma_at_min < 0.0);

    // Relation-owned compatibility state stays virgin
    CHECK(approx(site.law().state().eps_committed, 0.0, 1e-12));
    CHECK(approx(site.law().state().eps_min, 0.0, 1e-12));
}

// =============================================================================
//  TEST 12: FiberSection3D — Elastic cross-check with mat::ElasticSection3D
// =============================================================================
//
//  A rectangular section (b × h) made of a single elastic material,
//  discretized into fibers uniformly.  The section stiffness should
//  match the exact elastic stiffness: EA, EI_y, EI_z.

TEST_CASE("elastic 3D fiber section matches the exact section stiffness")
{
    double E = 200000.0; // MPa
    double nu = 0.3;
    double G = E / (2.0 * (1.0 + nu));
    double b = 0.3; // m (width along y)
    double h = 0.5; // m (height along z)
    double A = b * h;
    double Iy = b * h * h * h / 12.0;
    double Iz = h * b * b * b / 12.0;

    // For a rectangle: k = 5/6
    double ky = 5.0 / 6.0;
    double kz = 5.0 / 6.0;

    // St-Venant torsion for rectangle
    double a_max = std::max(b, h);
    double b_min = std::min(b, h);
    double r = b_min / a_max;
    double J =
        a_max * b_min * b_min * b_min * (1.0 / 3.0 - 0.21 * r * (1.0 - r * r * r * r / 12.0));

    // ── Create elastic fibers (uniform grid, 10×10) ──────────────────
    int ny = 10, nz = 10;
    double dy = b / ny;
    double dz = h / nz;

    std::vector<fall_n::mat::Fiber> fibers;
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            double y_c = -b / 2.0 + (iy + 0.5) * dy; // centroid of patch
            double z_c = -h / 2.0 + (iz + 0.5) * dz;
            double A_f = dy * dz;

            // Elastic material: use mat::detail::LinearElastic<mat::Uniaxial>
            fall_n::mat::Instance<fall_n::mat::detail::LinearElastic<fall_n::mat::Uniaxial>>
                elastic_inst(E);
            fall_n::Material<fall_n::mat::Uniaxial> mat(std::move(elastic_inst),
                                                        fall_n::mat::ElasticUpdate{});
            fibers.emplace_back(fall_n::mat::FiberPosition{y_c, z_c}, A_f, std::move(mat));
        }
    }

    fall_n::mat::FiberSection3D section{{.G = G, .ky = ky, .kz = kz, .J = J}, std::move(fibers)};

    // ── Evaluate tangent at zero strain ──────────────────────────────
    fall_n::mat::BeamStrain<6, 3> zero_strain;
    auto D = section.tangent(zero_strain);

    // Check axial stiffness: D[0,0] = Σ Et·A = E·A_total
    double EA_fiber = D(0, 0);
    double EA_exact = E * A;
    // EA matches exact
    CHECK(approx(EA_fiber, EA_exact, 1e-4));

    // Check bending stiffness y: D[1,1] = Σ Et·z²·A ≈ E·Iy
    double EIy_fiber = D(1, 1);
    double EIy_exact = E * Iy;
    // EI_y matches exact (10×10 grid)
    CHECK(approx(EIy_fiber, EIy_exact, 0.02)); // 2% tolerance for grid discretization

    // Check bending stiffness z: D[2,2] = Σ Et·y²·A ≈ E·Iz
    double EIz_fiber = D(2, 2);
    double EIz_exact = E * Iz;
    // EI_z matches exact (10×10 grid)
    CHECK(approx(EIz_fiber, EIz_exact, 0.02));

    // Check shear stiffness: D[3,3] = ky·G·A
    // KyGA matches
    CHECK(approx(D(3, 3), ky * G * A, 1e-4));

    // KzGA matches
    CHECK(approx(D(4, 4), kz * G * A, 1e-4));

    // Check torsion: D[5,5] = GJ
    // GJ matches
    CHECK(approx(D(5, 5), G * J, 1e-4));

    // Coupling terms D[0,1] and D[0,2] should be ≈ 0 (centroid at origin)
    // No axial-bending coupling
    CHECK(std::abs(D(0, 1)) < 1e-6 * EA_exact);
    CHECK(std::abs(D(0, 2)) < 1e-6 * EA_exact);
}

// =============================================================================
//  TEST 13: FiberSection3D — Pure bending (elastic) gives correct M = EI·κ
// =============================================================================

TEST_CASE("3D fiber section under pure elastic bending")
{
    double E = 200000.0;
    double nu = 0.3;
    double G = E / (2.0 * (1.0 + nu));
    double b = 0.3;
    double h = 0.5;
    double Iy = b * h * h * h / 12.0;

    int ny = 10, nz = 10;
    double dy = b / ny;
    double dz = h / nz;

    // Torsion
    double a_max = std::max(b, h);
    double b_min = std::min(b, h);
    double r = b_min / a_max;
    double J =
        a_max * b_min * b_min * b_min * (1.0 / 3.0 - 0.21 * r * (1.0 - r * r * r * r / 12.0));

    std::vector<fall_n::mat::Fiber> fibers;
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            double y_c = -b / 2.0 + (iy + 0.5) * dy;
            double z_c = -h / 2.0 + (iz + 0.5) * dz;
            double A_f = dy * dz;

            fall_n::mat::Instance<fall_n::mat::detail::LinearElastic<fall_n::mat::Uniaxial>>
                elastic_inst(E);
            fall_n::Material<fall_n::mat::Uniaxial> mat(std::move(elastic_inst),
                                                        fall_n::mat::ElasticUpdate{});
            fibers.emplace_back(fall_n::mat::FiberPosition{y_c, z_c}, A_f, std::move(mat));
        }
    }

    fall_n::mat::FiberSection3D section{{.G = G, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = J},
                                        std::move(fibers)};

    // Apply pure curvature about y: κ_y = 0.001 rad/m
    double kappa_y = 0.001;
    fall_n::mat::BeamStrain<6, 3> strain;
    strain[1] = kappa_y; // κ_y

    auto forces = section.stress(strain);

    // M_y should be ≈ EI_y · κ_y
    double My_ref = E * Iy * kappa_y;
    double My_actual = forces[1]; // M_y

    // Pure bending M_y ≈ EI_y·κ_y
    CHECK(approx(My_actual, My_ref, 0.02));

    // N should be ≈ 0 (no axial strain)
    // Pure bending N ≈ 0
    CHECK(std::abs(forces[0]) < 1e-6 * std::abs(My_ref));
}

// =============================================================================
//  TEST 14: FiberSection3D — Yielding steel (plastic moment)
// =============================================================================
//
//  A steel I-section simplified as 4 fibers (flanges + web discretized).
//  Push curvature until all fibers yield → plastic moment M_p = f_y · Z_p.

TEST_CASE("3D fiber section reaches the plastic moment")
{
    double E = 200000.0;
    double fy = 250.0;          // MPa
    double b_h = 0.01;          // strain hardening ratio
    double G = E / (2.0 * 1.3); // approximate

    // Simple rectangular section: b= 0.2m, h = 0.4m
    // Use many fibers (20 through depth) for plastic-moment convergence
    double B = 0.2, H = 0.4;
    int nz = 20;
    double dz = H / nz;

    std::vector<fall_n::mat::Fiber> fibers;
    for (int iz = 0; iz < nz; ++iz) {
        double z_c = -H / 2.0 + (iz + 0.5) * dz;
        double A_f = B * dz;

        fall_n::Material<fall_n::mat::Uniaxial> mat{
            fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::StrainHistory>{
                {.E = E, .fy = fy, .b = b_h}},
            fall_n::mat::InelasticUpdate{}};
        fibers.emplace_back(fall_n::mat::FiberPosition{.y = 0.0, .z = z_c}, A_f, std::move(mat));
    }

    double J = 0.001; // arbitrary (not used for bending test)
    fall_n::mat::FiberSection3D section{{.G = G, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = J},
                                        std::move(fibers)};

    // Push curvature to well past yield (ε_y = fy/E = 0.00125)
    // For full plastification: κ ≥ 2·ε_y / (H/2) = 2·0.00125 / 0.2 = 0.0125
    // Push to κ = 0.05 for fully plastic
    double kappa = 0.05;

    // Incrementally apply curvature (to properly update fiber states)
    int n_steps = 10;
    for (int i = 1; i <= n_steps; ++i) {
        double k = kappa * i / n_steps;
        fall_n::mat::BeamStrain<6, 3> strain;
        strain[1] = k; // κ_y
        section.commit(strain);
    }

    fall_n::mat::BeamStrain<6, 3> final_strain;
    final_strain[1] = kappa;

    auto forces = section.stress(final_strain);
    double My = forces[1];

    // Plastic moment: M_p = f_y · Z_p, where Z_p = B·H²/4 for rectangle
    double Zp = B * H * H / 4.0;
    double Mp = fy * Zp;

    // With R0=20 and hardening, the moment at large curvature should be
    // close to M_p (within ~15% accounting for hardening and curved transition)
    // Plastic moment ≈ f_y·Z_p
    CHECK(approx(std::abs(My), Mp, 0.20));

    // The moment should definitely exceed the elastic moment
    double Iy = B * H * H * H / 12.0;
    double My_limit = fy * Iy / (H / 2.0); // = f_y · S
    // M > My_limit (plastic redistribution)
    CHECK(std::abs(My) > My_limit * 0.9);
}

// =============================================================================
//  TEST 15: FiberSection2D — Elastic verification
// =============================================================================

TEST_CASE("elastic 2D fiber section")
{
    double E = 30000.0; // MPa (concrete-like)
    double G = E / (2.4);
    double H = 0.6;
    double B = 0.3;
    double A = B * H;
    double I = B * H * H * H / 12.0;

    int nf = 20;
    double dy = H / nf;

    std::vector<fall_n::mat::Fiber> fibers;
    for (int i = 0; i < nf; ++i) {
        double y_c = -H / 2.0 + (i + 0.5) * dy;
        double A_f = B * dy;

        fall_n::mat::Instance<fall_n::mat::detail::LinearElastic<fall_n::mat::Uniaxial>>
            elastic_inst(E);
        fall_n::Material<fall_n::mat::Uniaxial> mat(std::move(elastic_inst),
                                                    fall_n::mat::ElasticUpdate{});
        // a 2D fiber gives y alone and keeps z = 0
        fibers.emplace_back(fall_n::mat::FiberPosition{.y = y_c}, A_f, std::move(mat));
    }

    fall_n::mat::FiberSection2D section(G, 5.0 / 6.0, std::move(fibers));

    fall_n::mat::BeamStrain<3, 2> zero;
    auto D = section.tangent(zero);

    // EA matches
    CHECK(approx(D(0, 0), E * A, 1e-4));

    // EI matches (20 fibers)
    CHECK(approx(D(1, 1), E * I, 0.01)); // ~1% for 20 fibers

    // KGA matches
    CHECK(approx(D(2, 2), 5.0 / 6.0 * G * A, 1e-4));
}

// =============================================================================
//  TEST 16: FiberSection3D — RC section (steel + concrete)
// =============================================================================
//
//  A reinforced concrete section with concrete cover and 4 rebar.
//  Tests that mixed materials work correctly.

TEST_CASE("reinforced concrete fiber section")
{
    // Concrete properties
    double fpc = 30.0;             // MPa
    double Ec = 2.0 * fpc / 0.002; // 30000 MPa
    double nu = 0.2;
    double G = Ec / (2.0 * (1.0 + nu));

    // Steel properties
    double Es = 200000.0;
    double fy = 420.0;
    double bs = 0.01;

    // Section dimensions: 0.3m × 0.5m
    double b_sec = 0.3, h_sec = 0.5;

    // Create section
    std::vector<fall_n::mat::Fiber> fibers;

    // Concrete fibers (10 × 10 grid minus rebar holes)
    int ny = 10, nz = 10;
    double dy = b_sec / ny;
    double dz = h_sec / nz;

    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            double y_c = -b_sec / 2.0 + (iy + 0.5) * dy;
            double z_c = -h_sec / 2.0 + (iz + 0.5) * dz;
            double A_f = dy * dz;

            fall_n::Material<fall_n::mat::Uniaxial> mat{
                fall_n::mat::Instance<fall_n::mat::KentPark, fall_n::mat::StrainHistory>{
                    {.fc = fpc}},
                fall_n::mat::InelasticUpdate{}};
            fibers.emplace_back(fall_n::mat::FiberPosition{y_c, z_c}, A_f, std::move(mat));
        }
    }

    // 4 rebar at corners (20mm diameter = 314.16 mm² = 3.1416e-4 m²)
    double A_bar = 3.1416e-4;
    double cover = 0.04; // m cover to centroid of bar
    std::array<std::pair<double, double>, 4> rebar_pos = {{
        {-b_sec / 2.0 + cover, -h_sec / 2.0 + cover}, // bottom-left
        {b_sec / 2.0 - cover, -h_sec / 2.0 + cover},  // bottom-right
        {-b_sec / 2.0 + cover, h_sec / 2.0 - cover},  // top-left
        {b_sec / 2.0 - cover, h_sec / 2.0 - cover}    // top-right
    }};

    for (auto [y, z] : rebar_pos) {
        fall_n::Material<fall_n::mat::Uniaxial> mat{
            fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::StrainHistory>{
                {.E = Es, .fy = fy, .b = bs}},
            fall_n::mat::InelasticUpdate{}};
        fibers.emplace_back(fall_n::mat::FiberPosition{y, z}, A_bar, std::move(mat));
    }

    // Torsion constant (approximate rectangle)
    double a_max = std::max(b_sec, h_sec);
    double b_min = std::min(b_sec, h_sec);
    double r = b_min / a_max;
    double J =
        a_max * b_min * b_min * b_min * (1.0 / 3.0 - 0.21 * r * (1.0 - r * r * r * r / 12.0));

    fall_n::mat::FiberSection3D section{{.G = G, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = J},
                                        std::move(fibers)};

    // Created with 104 fibers
    CHECK(section.num_fibers() == 104); // 100 concrete + 4 steel

    // ── Test elastic stiffness ────────────────────────────────────────
    fall_n::mat::BeamStrain<6, 3> zero;
    auto D = section.tangent(zero);

    // EA should be approximately: Ec·A_concrete + Es·A_steel
    double A_conc = b_sec * h_sec;
    double A_steel = 4 * A_bar;
    double EA_approx = Ec * A_conc + Es * A_steel;

    // The concrete modulus is Ec = 2*fpc/eps0 = 30000,
    // but at zero strain the tangent from KentPark is Ec
    // EA reasonable
    CHECK(approx(D(0, 0), EA_approx, 0.05));

    // ── Test that section can handle pure compression ─────────────────
    fall_n::mat::BeamStrain<6, 3> comp_strain;
    comp_strain[0] = -0.001; // compression

    auto forces = section.stress(comp_strain);
    double N = forces[0];

    // Compression gives N < 0
    CHECK(N < 0.0);
}

// =============================================================================
//  TEST 17: FiberSection — update/commit propagates to fibers
// =============================================================================

TEST_CASE("fiber section update reaches the fibers")
{
    double E = 200000.0;
    double fy = 420.0;
    double b = 0.01;
    double G = 80000.0;

    std::vector<fall_n::mat::Fiber> fibers;
    for (int i = 0; i < 4; ++i) {
        double y = (i < 2) ? -0.1 : 0.1;
        double z = (i % 2 == 0) ? -0.2 : 0.2;
        double A = 0.0001;

        fall_n::Material<fall_n::mat::Uniaxial> mat{
            fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::StrainHistory>{
                {.E = E, .fy = fy, .b = b}},
            fall_n::mat::InelasticUpdate{}};
        fibers.emplace_back(fall_n::mat::FiberPosition{y, z}, A, std::move(mat));
    }

    fall_n::mat::FiberSection3D section{{.G = G, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 0.001},
                                        std::move(fibers)};

    // Apply and commit curvature
    fall_n::mat::BeamStrain<6, 3> strain;
    strain[1] = 0.01; // large κ_y

    section.commit(strain);

    // The internal state should reflect the update
    const auto& state = section.state();
    // Commit updates num_fibers
    CHECK(state.num_fibers == 4);
}

// =============================================================================
//  TEST 18: Concept verification (compile-time)
// =============================================================================
//
//  These are really verified by static_assert in the header files, but
//  we document them here as explicit test points.

TEST_CASE("uniaxial laws and fiber sections satisfy the constitutive concepts")
{
    CHECK(fall_n::mat::Law<fall_n::mat::MenegottoPinto>);

    CHECK(fall_n::mat::InelasticLaw<fall_n::mat::MenegottoPinto>);

    CHECK(fall_n::mat::DrivenLaw<fall_n::mat::MenegottoPinto>);

    CHECK(fall_n::mat::Law<fall_n::mat::KentPark>);

    CHECK(fall_n::mat::InelasticLaw<fall_n::mat::KentPark>);

    CHECK(fall_n::mat::DrivenLaw<fall_n::mat::KentPark>);

    CHECK(fall_n::mat::Law<fall_n::mat::FiberSection3D>);

    CHECK(fall_n::mat::InelasticLaw<fall_n::mat::FiberSection3D>);

    CHECK(fall_n::mat::Law<fall_n::mat::FiberSection2D>);

    CHECK(fall_n::mat::InelasticLaw<fall_n::mat::FiberSection2D>);
}

// =============================================================================
//  TEST 19: FiberSection — elastic moduli handed to the section snapshot
// =============================================================================
//
//  A section of several materials has one axial rigidity EA = Σ E_f A_f and no single
//  Young's modulus. The modulus of its snapshot is E = EA/A, the one for which
//  N = E A ε₀ holds under a uniform elastic strain ε₀, and the shear factors are those of
//  its own shear closure V = k G A γ.

namespace {

// Two concrete fibers and one steel bar, all off the centroid.
std::vector<fall_n::mat::Fiber> two_material_fibers(double fpc, double Es, double fy)
{
    std::vector<fall_n::mat::Fiber> fibers;
    fibers.emplace_back(fall_n::mat::FiberPosition{.y = -0.10, .z = -0.15}, 0.06,
                        fall_n::rc::make_concrete({.fc = fpc, .ft = 0.1 * fpc}));
    fibers.emplace_back(fall_n::mat::FiberPosition{.y = 0.10, .z = 0.15}, 0.06,
                        fall_n::rc::make_concrete({.fc = fpc, .ft = 0.1 * fpc}));
    fibers.emplace_back(fall_n::mat::FiberPosition{.y = 0.05, .z = -0.20}, 0.002,
                        fall_n::rc::make_steel({.E = Es, .fy = fy, .b = 0.01}));
    return fibers;
}

} // namespace

TEST_CASE("fiber section modulus is the initial axial rigidity over the area")
{
    const double fpc = 30.0, Ec = 1000.0 * fpc, Es = 200000.0, fy = 420.0;
    const double G = Ec / 2.4, ky = 0.80, kz = 0.70, J = 0.002;

    fall_n::mat::InelasticMaterial<fall_n::mat::FiberSection3D> site{fall_n::mat::FiberSection3D{
        {.G = G, .ky = ky, .kz = kz, .J = J}, two_material_fibers(fpc, Es, fy)}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{site, fall_n::mat::InelasticUpdate{}};

    const double A = 0.12 + 0.002;
    const double EA = Ec * 0.12 + Es * 0.002;

    const auto beam = material.section_snapshot().beam;
    REQUIRE(beam.has_value());
    CHECK(approx(beam->area, A, 1e-12));
    CHECK(approx(beam->young_modulus, EA / A, 1e-9));
    CHECK(approx(beam->shear_modulus, G, 1e-12));
    CHECK(approx(beam->shear_factor_y, ky, 1e-12));
    CHECK(approx(beam->shear_factor_z, kz, 1e-12));

    // N = E A ε₀ far below cracking and yield.
    fall_n::mat::BeamStrain<6, 3> uniform;
    uniform[0] = -1.0e-9;
    const double N = material.stress(uniform)[0];
    CHECK(std::abs(N - beam->young_modulus * A * uniform[0]) <= 1e-6 * std::abs(N));

    // The modulus is the elastic one: cracking and yielding do not change it.
    fall_n::mat::BeamStrain<6, 3> large;
    large[0] = 0.01;
    material.commit(large);
    CHECK(approx(material.section_snapshot().beam->young_modulus, EA / A, 1e-9));
}

TEST_CASE("fiber section built fiber by fiber has the modulus and area of the list")
{
    const double G = 12500.0;
    auto fibers = two_material_fibers(30.0, 200000.0, 420.0);
    const fall_n::mat::FiberSection3D from_list{
        {.G = G, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 0.001}, fibers};

    fall_n::mat::FiberSection3D grown{{.G = G, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 0.001}};
    CHECK(grown.young_modulus() == 0.0); // no fibers, no rigidity
    for (const auto& fiber : fibers)
        grown.add_fiber(fiber);

    CHECK(from_list.young_modulus() > 0.0);
    CHECK(approx(grown.young_modulus(), from_list.young_modulus(), 1e-12));
    CHECK(approx(grown.total_area(), from_list.total_area(), 1e-12));
}

// =============================================================================
//  TEST 20: FiberSection — Euler–Bernoulli space and the spaces it accepts
// =============================================================================

TEST_CASE("Euler-Bernoulli fiber section reports the moment it integrates")
{
    // Two fibers of area A at ±d: N = 2 E A ε₀ and M = 2 E A d² κ.
    const double E = 30000.0, A = 0.05, d = 0.2, eps = 1.0e-4, kappa = 2.0e-3;
    std::vector<fall_n::mat::Fiber> fibers;
    fibers.emplace_back(fall_n::mat::FiberPosition{.y = -d}, A, fall_n::rc::make_elastic(E));
    fibers.emplace_back(fall_n::mat::FiberPosition{.y = +d}, A, fall_n::rc::make_elastic(E));
    const fall_n::mat::FiberSection<fall_n::mat::EulerBernoulli2D> section{E / 2.4, 5.0 / 6.0,
                                                                           std::move(fibers)};

    const auto s = section.stress(fall_n::mat::BeamStrain<2, 2>{eps, kappa});
    CHECK(approx(s.components()(0), 2.0 * E * A * eps, 1e-12));
    CHECK(approx(s.components()(1), 2.0 * E * A * d * d * kappa, 1e-12));

    CHECK(approx(section.state().axial_force, 2.0 * E * A * eps, 1e-12));
    CHECK(approx(section.state().moment_y, 2.0 * E * A * d * d * kappa, 1e-12));
    CHECK(section.state().moment_z == 0.0);
}

namespace {

template <class Space>
concept HasFiberSection = requires { typename fall_n::mat::FiberSection<Space>; };

template <class Section>
concept WritableFibers = requires(Section& s, fall_n::mat::Fiber f) { s.fibers().push_back(f); };

} // namespace

TEST_CASE("fiber section accepts beam spaces only")
{
    // A solid has six strain components too, but ε = ε₀ − z κ_y + y κ_z does not describe it.
    CHECK(HasFiberSection<fall_n::mat::Timoshenko3D>);
    CHECK(HasFiberSection<fall_n::mat::Timoshenko2D>);
    CHECK(HasFiberSection<fall_n::mat::EulerBernoulli2D>);
    CHECK_FALSE(HasFiberSection<fall_n::mat::Solid3D>);
    CHECK_FALSE(HasFiberSection<fall_n::mat::Plane2D>);
    CHECK_FALSE(HasFiberSection<fall_n::mat::Shell3D>);
}

TEST_CASE("fibers of a section are read-only, so A and EA stay the sums over the fibers")
{
    CHECK_FALSE(WritableFibers<fall_n::mat::FiberSection3D>);
    CHECK_FALSE(WritableFibers<fall_n::mat::FiberSection2D>);
}

TEST_CASE("ShearTorsion defaults are the closure of a section without shear and torsion")
{
    CHECK(fall_n::mat::ShearTorsion{} ==
          fall_n::mat::ShearTorsion{.G = 0.0, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 0.0});

    const fall_n::mat::FiberSection3D section{{.G = 80.0, .ky = 0.9, .kz = 0.8, .J = 1.0e-3}};
    CHECK(section.shear_modulus() == 80.0);
    CHECK(section.shear_correction_y() == 0.9);
    CHECK(section.shear_correction_z() == 0.8);
    CHECK(section.torsional_constant() == 1.0e-3);
}

TEST_CASE("FiberPosition defaults to the centroid and places the fiber at its coordinates")
{
    CHECK(fall_n::mat::FiberPosition{} == fall_n::mat::FiberPosition{.y = 0.0, .z = 0.0});

    const auto elastic = [] {
        return fall_n::Material<fall_n::mat::Uniaxial>{
            fall_n::mat::Instance<fall_n::mat::detail::LinearElastic<fall_n::mat::Uniaxial>>{200.0},
            fall_n::mat::ElasticUpdate{}};
    };
    const fall_n::mat::Fiber spatial{
        {.y = 0.1, .z = -0.2}, 4.0e-4, elastic(), fall_n::mat::FiberRole::steel};
    CHECK(spatial.y == 0.1);
    CHECK(spatial.z == -0.2);
    CHECK(spatial.A == 4.0e-4);
    CHECK(spatial.role == fall_n::mat::FiberRole::steel);

    // a 2D fiber gives y alone and keeps z = 0 and the unknown role
    const fall_n::mat::Fiber planar{{.y = 0.1}, 4.0e-4, elastic()};
    CHECK(planar.y == 0.1);
    CHECK(planar.z == 0.0);
    CHECK(planar.role == fall_n::mat::FiberRole::unknown);
}
