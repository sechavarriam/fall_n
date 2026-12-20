// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the Saint Venant-Kirchhoff and compressible Neo-Hookean models through the
// SymmetricTensor2 / Tensor4 API: energy, stress, tangent, symmetry and manufactured states.
//
// The random strains come from one seeded generator shared by the test cases, so the
// values each case sees depend on running the cases in file order (the doctest default).

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>

#include "check.hh"
#include "doctest.h"

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>

using namespace fall_n::mat;

namespace {

constexpr bool approx(double a, double b, double tol = 1e-10)
{
    return std::abs(a - b) <= tol;
}

// ── Random small-deformation helpers ─────────────────────────────────────────

std::mt19937 rng{42};
std::uniform_real_distribution<double> dist{-0.03, 0.03};
double rand_small()
{
    return dist(rng);
}

/// Build a random SymmetricTensor2 for testing (small magnitude).
template <std::size_t dim>
fall_n::math::SymmetricTensor2<dim> random_strain()
{
    fall_n::math::SymmetricTensor2<dim> E;
    constexpr std::size_t N = fall_n::math::voigt_size<dim>();
    for (std::size_t k = 0; k < N; ++k)
        E[k] = rand_small();
    return E;
}

// Reference Lamé parameters for tests:  E = 200, ν = 0.3
constexpr double E_ref = 200.0;
constexpr double nu_ref = 0.3;
constexpr double lam_ref = E_ref * nu_ref / ((1.0 + nu_ref) * (1.0 - 2.0 * nu_ref));
constexpr double mu_ref = E_ref / (2.0 * (1.0 + nu_ref));

} // anonymous namespace

// =============================================================================
//  Compile-time concept verification
// =============================================================================

TEST_CASE("hyperelastic models satisfy the model concept")
{
    static_assert(StoredEnergy<fall_n::mat::SaintVenantKirchhoff<1>>);
    static_assert(StoredEnergy<fall_n::mat::SaintVenantKirchhoff<2>>);
    static_assert(StoredEnergy<fall_n::mat::SaintVenantKirchhoff<3>>);
    static_assert(StoredEnergy<NeoHookean<1>>);
    static_assert(StoredEnergy<NeoHookean<2>>);
    static_assert(StoredEnergy<NeoHookean<3>>);

    // SVK has constant tangent, Neo-Hookean does not
    static_assert(fall_n::mat::SaintVenantKirchhoff<3>::has_constant_tangent);
    static_assert(!NeoHookean<3>::has_constant_tangent);

    // Runtime marker for the static_asserts above.
    CHECK(true);
}

// =============================================================================
//  SVK energy, stress, tangent (analytical verification)
// =============================================================================

TEST_CASE("SVK energy")
{
    fall_n::mat::SaintVenantKirchhoff<3> svk{lam_ref, mu_ref};

    // Zero strain → zero energy
    auto E0 = fall_n::math::SymmetricTensor2<3>::zero();
    CHECK(approx(svk.energy(E0), 0.0));

    // Pure uniaxial: E = diag(0.1, 0, 0)
    fall_n::math::SymmetricTensor2<3> E1{0.1, 0.0, 0.0, 0.0, 0.0, 0.0};
    // W = λ/2 (0.1)² + μ (0.1)² = (λ/2 + μ) · 0.01
    double expected = (0.5 * lam_ref + mu_ref) * 0.01;
    CHECK(approx(svk.energy(E1), expected, 1e-12));

    // Pure shear: E = (0, 0, 0, 0, 0, 0.05)  i.e. E₁₂ = 0.05
    fall_n::math::SymmetricTensor2<3> E2{0.0, 0.0, 0.0, 0.0, 0.0, 0.05};
    // tr(E) = 0, E:E = 2·(0.05)² = 0.005 (factor 2 for off-diagonal)
    double exp2 = mu_ref * 0.005;
    CHECK(approx(svk.energy(E2), exp2, 1e-12));
}

TEST_CASE("SVK stress")
{
    fall_n::mat::SaintVenantKirchhoff<3> svk{lam_ref, mu_ref};

    // Zero strain → zero stress
    auto E0 = fall_n::math::SymmetricTensor2<3>::zero();
    auto S0 = svk.second_piola_kirchhoff(E0);
    double max_S0 = 0.0;
    for (std::size_t k = 0; k < 6; ++k)
        max_S0 = std::max(max_S0, std::abs(S0[k]));
    CHECK(max_S0 < 1e-15);

    // Uniaxial: E = diag(0.1, 0, 0)
    fall_n::math::SymmetricTensor2<3> E1{0.1, 0.0, 0.0, 0.0, 0.0, 0.0};
    auto S1 = svk.second_piola_kirchhoff(E1);
    // S₁₁ = λ·0.1 + 2μ·0.1 = (λ+2μ)·0.1
    // S₂₂ = λ·0.1, S₃₃ = λ·0.1, shears = 0
    CHECK(approx(S1[0], (lam_ref + 2.0 * mu_ref) * 0.1, 1e-12));
    CHECK(approx(S1[1], lam_ref * 0.1, 1e-12));
    CHECK(approx(S1[2], lam_ref * 0.1, 1e-12));
    CHECK((approx(S1[3], 0.0) && approx(S1[4], 0.0) && approx(S1[5], 0.0)));

    // Pure shear: E₁₂ = 0.05 → S₁₂ = 2μ·0.05
    fall_n::math::SymmetricTensor2<3> E2{0.0, 0.0, 0.0, 0.0, 0.0, 0.05};
    auto S2 = svk.second_piola_kirchhoff(E2);
    CHECK(approx(S2[5], 2.0 * mu_ref * 0.05, 1e-12));
    CHECK((approx(S2[0], 0.0, 1e-12) && approx(S2[1], 0.0, 1e-12) && approx(S2[2], 0.0, 1e-12)));
}

TEST_CASE("SVK tangent equals the isotropic Lamé tensor")
{
    fall_n::mat::SaintVenantKirchhoff<3> svk{lam_ref, mu_ref};

    auto E = random_strain<3>();
    auto C1 = svk.material_tangent(E);
    auto C2 = svk.material_tangent(); // constant: should be identical

    auto C_ref = fall_n::math::Tensor4<3>::isotropic_lame(lam_ref, mu_ref);

    CHECK((C1.is_close(C_ref, 1e-14) && C2.is_close(C_ref, 1e-14)));

    // Major symmetry
    CHECK(C1.has_major_symmetry(1e-14));
}

TEST_CASE("SVK in one and two dimensions")
{
    {
        fall_n::mat::SaintVenantKirchhoff<1> svk1{lam_ref, mu_ref};
        fall_n::math::SymmetricTensor2<1> E1{0.05};
        // W = (λ/2 + μ)·E² = (λ/2+μ)·0.0025
        double W = svk1.energy(E1);
        CHECK(approx(W, (0.5 * lam_ref + mu_ref) * 0.0025, 1e-14));

        auto S = svk1.second_piola_kirchhoff(E1);
        CHECK(approx(S[0], (lam_ref + 2.0 * mu_ref) * 0.05, 1e-14));
    }
    {
        fall_n::mat::SaintVenantKirchhoff<2> svk2{lam_ref, mu_ref};
        fall_n::math::SymmetricTensor2<2> E2{0.03, 0.02, 0.01}; // {E11, E22, E12}
        auto S = svk2.second_piola_kirchhoff(E2);
        // S11 = λ(0.03+0.02) + 2μ·0.03
        double S_11_ref = lam_ref * 0.05 + 2.0 * mu_ref * 0.03;
        CHECK(approx(S[0], S_11_ref, 1e-12));
    }
}

// =============================================================================
//  SVK tangent matches isotropic Lamé tensor
// =============================================================================

TEST_CASE("SVK matches linear elasticity")
{
    fall_n::mat::SaintVenantKirchhoff<3> svk{lam_ref, mu_ref};

    // SVK Voigt matrix must equal the isotropic Lamé tangent
    auto C_svk = svk.material_tangent();
    auto C_ref = fall_n::math::Tensor4<3>::isotropic_lame(lam_ref, mu_ref);

    CHECK(C_svk.is_close(C_ref, 1e-14));

    // Verify Voigt matrices match as well
    double max_diff = (C_svk.matrix() - C_ref.matrix()).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-14);

    // Verify stress = C_mixed * engineering_strain for arbitrary E
    auto E = random_strain<3>();
    auto S = svk.second_piola_kirchhoff(E);

    // The mixed tangent maps engineering Voigt ε_eng to tensor Voigt S.
    // For SVK: S = λtr(E)I + 2μE, and the mixed tangent is C_ref.
    // So S_voigt = C_ref.voigt_matrix() * ε_eng, where ε_eng = E.voigt_engineering().
    Eigen::Vector<double, 6> eps_eng = E.voigt_engineering();
    Eigen::Vector<double, 6> S_ref = C_ref.matrix() * eps_eng;

    double stress_err = 0.0;
    for (std::size_t k = 0; k < 6; ++k)
        stress_err = std::max(stress_err, std::abs(S[k] - S_ref(static_cast<Eigen::Index>(k))));
    CHECK(stress_err < 1e-12);
}

// =============================================================================
//  Neo-Hookean: stress at zero strain → S = 0
// =============================================================================

TEST_CASE("Neo-Hookean energy and stress vanish at zero strain")
{
    NeoHookean<3> nh{lam_ref, mu_ref};
    auto E0 = fall_n::math::SymmetricTensor2<3>::zero();

    // Energy at E=0: W = μ/2(3-3) - μ·0 + λ/2·0 = 0
    CHECK(approx(nh.energy(E0), 0.0, 1e-14));

    // Stress at E=0: S = μ(I-I) + λ·0·I = 0
    auto S0 = nh.second_piola_kirchhoff(E0);
    double max_S = 0.0;
    for (std::size_t k = 0; k < 6; ++k)
        max_S = std::max(max_S, std::abs(S0[k]));
    CHECK(max_S < 1e-14);
}

// =============================================================================
//  Neo-Hookean tangent at zero strain → isotropic Lamé
// =============================================================================

TEST_CASE("Neo-Hookean tangent at zero strain equals the isotropic Lamé tensor")
{
    NeoHookean<3> nh{lam_ref, mu_ref};
    auto E0 = fall_n::math::SymmetricTensor2<3>::zero();

    auto C_nh = nh.material_tangent(E0);
    auto C_ref = fall_n::math::Tensor4<3>::isotropic_lame(lam_ref, mu_ref);

    CHECK(C_nh.is_close(C_ref, 1e-12));

    // Also check 1D and 2D
    {
        NeoHookean<1> nh1{lam_ref, mu_ref};
        auto C1 = nh1.material_tangent(fall_n::math::SymmetricTensor2<1>::zero());
        CHECK(approx(C1(0, 0), lam_ref + 2.0 * mu_ref, 1e-12));
    }
    {
        NeoHookean<2> nh2{lam_ref, mu_ref};
        auto C2 = nh2.material_tangent(fall_n::math::SymmetricTensor2<2>::zero());
        auto Cr = fall_n::math::Tensor4<2>::isotropic_lame(lam_ref, mu_ref);
        CHECK(C2.is_close(Cr, 1e-12));
    }
}

// =============================================================================
//  Neo-Hookean stress = ∂W/∂E (numerical derivative)
// =============================================================================

template <std::size_t dim>
void check_nh_stress()
{
    NeoHookean<dim> nh{lam_ref, mu_ref};
    auto E = random_strain<dim>();
    auto S = nh.second_piola_kirchhoff(E);

    // Numerical derivative: S_k = ∂W/∂E_k
    // where E_k is the k-th tensor Voigt component.
    // For diagonal (k < dim): ∂W/∂E_kk directly.
    // For off-diagonal (k ≥ dim): ∂W/∂E_ij, but E_ij appears twice in E:E,
    //   so the derivative accounts for the symmetry factor.
    constexpr std::size_t N = fall_n::math::voigt_size<dim>();
    const double h = 1e-7;
    double max_err = 0.0;

    for (std::size_t k = 0; k < N; ++k) {
        fall_n::math::SymmetricTensor2<dim> E_p = E, E_m = E;
        E_p[k] += h;
        E_m[k] -= h;

        double W_p = nh.energy(E_p);
        double W_m = nh.energy(E_m);

        // ∂W/∂(voigt_k) via central differences
        double dW_num = (W_p - W_m) / (2.0 * h);

        // For off-diagonal components: the Voigt component E[k] = E_ij,
        // and the actual derivative ∂W/∂E_ij differs from ∂W/∂(voigt_k)
        // by a factor of 2 because E_ij = E_ji.
        // Specifically: dW/d(voigt_k) = S[k] for diagonal,
        //               dW/d(voigt_k) = 2·S[k] for off-diagonal.
        double S_ref = (k >= dim) ? dW_num / 2.0 : dW_num;

        max_err = std::max(max_err, std::abs(S[k] - S_ref));
    }
    INFO("dim = " << dim);
    CHECK(max_err < 1e-6);
}

TEST_CASE("Neo-Hookean stress equals the energy derivative")
{
    check_nh_stress<1>();
    check_nh_stress<2>();
    check_nh_stress<3>();
}

// =============================================================================
//  Neo-Hookean tangent = ∂S/∂E (numerical derivative)
// =============================================================================

template <std::size_t dim>
void check_nh_tangent()
{
    NeoHookean<dim> nh{lam_ref, mu_ref};
    auto E = random_strain<dim>();
    auto CC = nh.material_tangent(E);

    // The material_tangent returns the mixed Voigt tangent:
    //   CC_mixed(A,B) = ∂S_A / ∂ε_eng_B
    //
    // At the model level, with tensor Voigt perturbations:
    //   CC_raw(A,B) = ℂ_{i(A)j(A)k(B)l(B)}
    //
    // The relationship to the numerical derivative ∂S_A/∂E_B (tensor Voigt)
    // is:
    //   CC_raw(A,B) = ∂S_A / ∂E_B                  for B < dim (normal)
    //   CC_raw(A,B) = ½ · ∂S_A / ∂E_B              for B ≥ dim (shear)
    //
    // because perturbing voigt_[B] (off-diagonal) changes E_kl AND E_lk.

    constexpr std::size_t N = fall_n::math::voigt_size<dim>();
    const double h = 1e-7;
    double max_err = 0.0;

    for (std::size_t B = 0; B < N; ++B) {
        fall_n::math::SymmetricTensor2<dim> E_p = E, E_m = E;
        E_p[B] += h;
        E_m[B] -= h;

        auto S_p = nh.second_piola_kirchhoff(E_p);
        auto S_m = nh.second_piola_kirchhoff(E_m);

        for (std::size_t A = 0; A < N; ++A) {
            double dS_num = (S_p[A] - S_m[A]) / (2.0 * h);

            // The raw component ℂ_{ijkl} vs numerical ∂S_A/∂(voigt_B):
            //   For B normal: they're identical.
            //   For B shear:  ∂S_A/∂(voigt_B) = 2·ℂ_{..}  (because the tensor
            //     perturbation hits both E_kl and E_lk in E:E and tr(E),
            //     but voigt_B stores E_kl only once).
            double CC_exact = CC(A, B);
            double CC_fd = (B >= dim) ? dS_num * 0.5 : dS_num;

            max_err = std::max(max_err, std::abs(CC_exact - CC_fd));
        }
    }
    INFO("dim = " << dim);
    CHECK(max_err < 1e-5);
}

TEST_CASE("Neo-Hookean tangent equals the stress derivative")
{
    check_nh_tangent<1>();
    check_nh_tangent<2>();
    check_nh_tangent<3>();
}

// =============================================================================
//  Neo-Hookean tangent major symmetry
// =============================================================================

TEST_CASE("Neo-Hookean tangent has major symmetry")
{
    NeoHookean<3> nh{lam_ref, mu_ref};

    auto E = random_strain<3>();
    auto CC = nh.material_tangent(E);
    CHECK(CC.has_major_symmetry(1e-12));

    NeoHookean<2> nh2{lam_ref, mu_ref};
    auto E2 = random_strain<2>();
    auto CC2 = nh2.material_tangent(E2);
    CHECK(CC2.has_major_symmetry(1e-12));

    NeoHookean<1> nh1{lam_ref, mu_ref};
    auto E1 = random_strain<1>();
    auto CC1 = nh1.material_tangent(E1);
    CHECK(CC1.has_major_symmetry(1e-12));
}

// =============================================================================
//  Voigt conversion round-trips
// =============================================================================

TEST_CASE("Voigt conversions round-trip")
{
    // SymmetricTensor2 tensor Voigt ↔ engineering Voigt round-trip (3D)
    fall_n::math::SymmetricTensor2<3> E{0.03, 0.02, 0.01, 0.005, -0.004, 0.007};
    auto eng = E.voigt_engineering();

    // Engineering: normals same, shears doubled
    bool ok = true;
    for (std::size_t k = 0; k < 3; ++k)
        if (std::abs(eng(static_cast<Eigen::Index>(k)) - E[k]) > 1e-15)
            ok = false;
    for (std::size_t k = 3; k < 6; ++k)
        if (std::abs(eng(static_cast<Eigen::Index>(k)) - 2.0 * E[k]) > 1e-15)
            ok = false;
    CHECK(ok);

    // Reconstruct tensor Voigt from engineering
    fall_n::math::SymmetricTensor2<3> E_back;
    for (std::size_t k = 0; k < 3; ++k)
        E_back[k] = eng(static_cast<Eigen::Index>(k));
    for (std::size_t k = 3; k < 6; ++k)
        E_back[k] = eng(static_cast<Eigen::Index>(k)) * 0.5;
    ok = true;
    for (std::size_t k = 0; k < 6; ++k)
        if (std::abs(E_back[k] - E[k]) > 1e-15)
            ok = false;
    CHECK(ok);

    // 2D
    {
        fall_n::math::SymmetricTensor2<2> E2{0.03, 0.02, 0.01};
        auto eng2 = E2.voigt_engineering();
        CHECK((approx(eng2(0), 0.03) && approx(eng2(1), 0.02) && approx(eng2(2), 0.02))); // 2*0.01
    }

    // 1D
    {
        fall_n::math::SymmetricTensor2<1> E1{0.05};
        auto eng1 = E1.voigt_engineering();
        CHECK(approx(eng1(0), 0.05));
    }
}

// =============================================================================
//  Manufactured deformation states
// =============================================================================

TEST_CASE("Neo-Hookean uniaxial extension")
{
    // Uniaxial extension: F = diag(λ, 1, 1), λ = 1.1
    // C = diag(λ², 1, 1), E = diag((λ²-1)/2, 0, 0)
    const double stretch = 1.1;
    const double E_11 = 0.5 * (stretch * stretch - 1.0);

    NeoHookean<3> nh{lam_ref, mu_ref};
    fall_n::math::SymmetricTensor2<3> E{E_11, 0.0, 0.0, 0.0, 0.0, 0.0};

    auto S = nh.second_piola_kirchhoff(E);

    // Analytical: C = diag(1.21, 1, 1), C⁻¹ = diag(1/1.21, 1, 1)
    // J = 1.1, lnJ = ln(1.1)
    double C_11 = stretch * stretch;
    double C_11_inv = 1.0 / C_11;
    double J = stretch;
    double lnJ = std::log(J);

    double S_11_ref = mu_ref * (1.0 - C_11_inv) + lam_ref * lnJ * C_11_inv;
    double S_22_ref = mu_ref * (1.0 - 1.0) + lam_ref * lnJ * 1.0; // = λ·lnJ

    CHECK(approx(S[0], S_11_ref, 1e-10));
    CHECK(approx(S[1], S_22_ref, 1e-10));
    CHECK(approx(S[2], S_22_ref, 1e-10));
    CHECK((approx(S[3], 0.0, 1e-12) && approx(S[4], 0.0, 1e-12) && approx(S[5], 0.0, 1e-12)));
}

TEST_CASE("Neo-Hookean hydrostatic expansion")
{
    // Hydrostatic expansion: F = λI, C = λ²I, E = (λ²-1)/2 I
    const double stretch = 1.05;
    const double Ekk = 0.5 * (stretch * stretch - 1.0);

    NeoHookean<3> nh{lam_ref, mu_ref};
    fall_n::math::SymmetricTensor2<3> E{Ekk, Ekk, Ekk, 0.0, 0.0, 0.0};

    auto S = nh.second_piola_kirchhoff(E);

    // C = λ²·I, C⁻¹ = (1/λ²)·I, J = λ³, lnJ = 3·ln(λ)
    double J = stretch * stretch * stretch;
    double lnJ = std::log(J);
    double C_inv_kk = 1.0 / (stretch * stretch);

    // S is isotropic: S = (μ(1 - 1/λ²) + λ·lnJ/λ²)·I
    double S_exp = mu_ref * (1.0 - C_inv_kk) + lam_ref * lnJ * C_inv_kk;

    CHECK(approx(S[0], S_exp, 1e-10));
    CHECK(approx(S[1], S_exp, 1e-10));
    CHECK(approx(S[2], S_exp, 1e-10));
    CHECK((approx(S[3], 0.0, 1e-12) && approx(S[4], 0.0, 1e-12) && approx(S[5], 0.0, 1e-12)));
}

TEST_CASE("Neo-Hookean simple shear")
{
    // Simple shear: F = [[1, γ, 0],[0, 1, 0],[0, 0, 1]], γ = 0.1
    // C = [[1, γ, 0],[γ, 1+γ², 0],[0, 0, 1]]
    // E = [[0, γ/2, 0],[γ/2, γ²/2, 0],[0, 0, 0]]
    const double gamma = 0.1;

    NeoHookean<3> nh{lam_ref, mu_ref};
    fall_n::math::SymmetricTensor2<3> E{0.0, 0.5 * gamma * gamma, 0.0, 0.0, 0.0, 0.5 * gamma};
    // Voigt: {E11=0, E22=γ²/2, E33=0, E23=0, E13=0, E12=γ/2}

    auto S = nh.second_piola_kirchhoff(E);

    // Verify det(F) = 1 for simple shear → J = 1, lnJ = 0
    // C = 2E + I → det(C) = 1 (for simple shear)
    auto C_check = E * 2.0 + fall_n::math::SymmetricTensor2<3>::identity();
    CHECK(approx(C_check.determinant(), 1.0, 1e-10));

    // S should have S₁₂ ≠ 0 (shear response)
    CHECK(std::abs(S[5]) > 1e-6);

    // Since J=1 → lnJ=0, S = μ(I - C⁻¹) + 0 = μ(I - C⁻¹)
    auto C = E * 2.0 + fall_n::math::SymmetricTensor2<3>::identity();
    auto C_inv = C.inverse();
    auto I = fall_n::math::SymmetricTensor2<3>::identity();
    auto S_ref = (I - C_inv) * mu_ref;

    double max_err = 0.0;
    for (std::size_t k = 0; k < 6; ++k)
        max_err = std::max(max_err, std::abs(S[k] - S_ref[k]));
    CHECK(max_err < 1e-10);
}

// =============================================================================
//  Small strain limit: Neo-Hookean ≈ SVK
// =============================================================================

template <std::size_t dim>
void check_linear_limit()
{
    fall_n::mat::SaintVenantKirchhoff<dim> svk{lam_ref, mu_ref};
    NeoHookean<dim> nh{lam_ref, mu_ref};

    // Very small strain (1e-8 scale)
    constexpr std::size_t N = fall_n::math::voigt_size<dim>();
    fall_n::math::SymmetricTensor2<dim> E;
    for (std::size_t k = 0; k < N; ++k)
        E[k] = 1e-8 * (static_cast<double>(k) + 1.0);

    auto S_svk = svk.second_piola_kirchhoff(E);
    auto S_nh = nh.second_piola_kirchhoff(E);

    double max_diff = 0.0;
    for (std::size_t k = 0; k < N; ++k)
        max_diff = std::max(max_diff, std::abs(S_svk[k] - S_nh[k]));

    // Difference should be O(E²) ≈ 1e-16 (amplified by Lamé params)
    INFO("dim = " << dim);
    CHECK(max_diff < 1e-10);
}

TEST_CASE("Neo-Hookean reduces to SVK in the small strain limit")
{
    check_linear_limit<1>();
    check_linear_limit<2>();
    check_linear_limit<3>();
}

// =============================================================================
//  Model-level integration
// =============================================================================

TEST_CASE("Neo-Hookean model-level stress, tangent and energy")
{
    // Model-level compute at the SymmetricTensor2 API level,
    // as the relation adapter does it (eng → tensor → S).

    NeoHookean<3> nh{lam_ref, mu_ref};

    // Build a tensor Voigt strain from uniaxial extension
    fall_n::math::SymmetricTensor2<3> E{0.105, 0.0, 0.0, 0.0, 0.0, 0.0};

    auto S = nh.second_piola_kirchhoff(E);
    auto C = nh.material_tangent(E);

    // Verify S is non-zero and physically reasonable
    CHECK(S[0] > 0.0);

    // Verify tangent has major symmetry
    CHECK(C.has_major_symmetry(1e-12));

    // Verify tangent (numerical) matches tangent (analytical)
    // Using tensor Voigt perturbations and accounting for the
    // off-diagonal factor (same as the tangent derivative test above)
    constexpr std::size_t N = 6;
    const double h = 1e-7;
    double max_err = 0.0;
    for (std::size_t B = 0; B < N; ++B) {
        fall_n::math::SymmetricTensor2<3> E_p = E, E_m = E;
        E_p[B] += h;
        E_m[B] -= h;

        auto S_p = nh.second_piola_kirchhoff(E_p);
        auto S_m = nh.second_piola_kirchhoff(E_m);

        for (std::size_t A = 0; A < N; ++A) {
            double dS_num = (S_p[A] - S_m[A]) / (2.0 * h);
            double CC_fd = (B >= 3) ? dS_num * 0.5 : dS_num;
            max_err = std::max(max_err, std::abs(C(A, B) - CC_fd));
        }
    }
    CHECK(max_err < 1e-5);

    // Also test SVK energy
    fall_n::mat::SaintVenantKirchhoff<3> svk{lam_ref, mu_ref};
    double W = svk.energy(E);
    double W_exp = (0.5 * lam_ref + mu_ref) * 0.105 * 0.105;
    CHECK(approx(W, W_exp, 1e-12));
}

TEST_CASE("model-level stress and tangent in one and two dimensions")
{
    // 1D: SVK model directly
    {
        fall_n::mat::SaintVenantKirchhoff<1> svk1{lam_ref, mu_ref};
        fall_n::math::SymmetricTensor2<1> E1{0.05};
        auto S1 = svk1.second_piola_kirchhoff(E1);
        CHECK(approx(S1[0], (lam_ref + 2.0 * mu_ref) * 0.05, 1e-12));
    }

    // 2D: NH model directly
    {
        NeoHookean<2> nh2{lam_ref, mu_ref};
        fall_n::math::SymmetricTensor2<2> E2{0.02, 0.01, 0.0025}; // tensor Voigt: E12 = γ/2

        auto S2 = nh2.second_piola_kirchhoff(E2);
        (void)S2; // verify it compiles; value checked via tangent symmetry
        auto C2 = nh2.material_tangent(E2);

        CHECK(C2.has_major_symmetry(1e-12));
    }
}

// =============================================================================
//  Energy: non-negativity and compression resistance (Neo-Hookean)
// =============================================================================

TEST_CASE("Neo-Hookean energy is positive and grows with strain")
{
    NeoHookean<3> nh{lam_ref, mu_ref};

    // Energy at zero deformation = 0
    CHECK(approx(nh.energy(fall_n::math::SymmetricTensor2<3>::zero()), 0.0, 1e-14));

    // Energy under moderate extension should be positive
    fall_n::math::SymmetricTensor2<3> E_ext{0.1, 0.0, 0.0, 0.0, 0.0, 0.0};
    CHECK(nh.energy(E_ext) > 0.0);

    // Energy under moderate compression (but still J > 0)
    // E11 = -0.05 → C11 = 0.9, J = √0.9 > 0
    fall_n::math::SymmetricTensor2<3> E_comp{-0.05, 0.0, 0.0, 0.0, 0.0, 0.0};
    CHECK(nh.energy(E_comp) > 0.0);

    // Energy should increase with deformation magnitude
    double W1 = nh.energy(fall_n::math::SymmetricTensor2<3>{0.01, 0.0, 0.0, 0.0, 0.0, 0.0});
    double W2 = nh.energy(fall_n::math::SymmetricTensor2<3>{0.1, 0.0, 0.0, 0.0, 0.0, 0.0});
    CHECK(W2 > W1);
}

// =============================================================================
//  Parameter access
// =============================================================================

TEST_CASE("parameter access from E and nu")
{
    auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_ref, nu_ref);
    CHECK(approx(svk.lam(), lam_ref, 1e-10));
    CHECK(approx(svk.mu(), mu_ref, 1e-10));
    CHECK(approx(svk.young_modulus(), E_ref, 1e-10));
    CHECK(approx(svk.poisson_ratio(), nu_ref, 1e-10));

    auto nh = NeoHookean<3>::from_E_nu(E_ref, nu_ref);
    CHECK(approx(nh.lam(), lam_ref, 1e-10));
    CHECK(approx(nh.mu(), mu_ref, 1e-10));
    CHECK(approx(nh.young_modulus(), E_ref, 1e-10));
    CHECK(approx(nh.poisson_ratio(), nu_ref, 1e-10));
}

namespace {

/// Whether `Model m;`, with no initializer, has λ = μ = 0. An indeterminate parameter is not a
/// constant expression, so the static_assert below also rejects a read of one.
template <typename Model>
constexpr bool defaults_are_zero()
{
    Model model;
    return model.lam() == 0.0 && model.mu() == 0.0;
}

} // anonymous namespace

TEST_CASE("a model declared without initializer has zero parameters")
{
    static_assert(defaults_are_zero<SaintVenantKirchhoff<3>>());
    static_assert(defaults_are_zero<NeoHookean<3>>());

    const HyperelasticRelation<NeoHookean<3>> relation;
    CHECK(relation.potential().lam() == 0.0);
    CHECK(relation.potential().mu() == 0.0);
}

TEST_CASE("a Poisson ratio outside (-1, 1/2) is rejected")
{
    for (const double nu : {0.5, 0.7, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        CHECK_THROWS_KIND((void)SaintVenantKirchhoff<3>::from_E_nu(E_ref, nu),
                          fall_n::ErrorKind::input);
        CHECK_THROWS_KIND((void)NeoHookean<3>::from_E_nu(E_ref, nu), fall_n::ErrorKind::input);
    }
    CHECK_NOTHROW((void)NeoHookean<3>::from_E_nu(E_ref, 0.499));
}

TEST_CASE("a Young's modulus that is not positive is rejected")
{
    for (const double E : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
        CHECK_THROWS_KIND((void)SaintVenantKirchhoff<3>::from_E_nu(E, 0.3),
                          fall_n::ErrorKind::input);
        CHECK_THROWS_KIND((void)NeoHookean<3>::from_E_nu(E, 0.3), fall_n::ErrorKind::input);
    }
}
