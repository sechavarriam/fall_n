// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the continuum tensor module: Tensor2, SymmetricTensor2 and Tensor4 algebra,
// multi-index subscripts, polar decomposition, push-forward and pull-back, strain and
// stress measures, and the 2D specialisations.

#include <cmath>
#include <cstddef>
#include <numbers>

#include "doctest.h"

// ── Include the full continuum module ────────────────────────────────────────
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

// ── Helpers ──────────────────────────────────────────────────────────────────

namespace {

constexpr bool approx(double a, double b, double tol = 1e-10)
{
    return std::abs(a - b) <= tol;
}

} // anonymous namespace

// =============================================================================
//  Tensor2 tests
// =============================================================================

TEST_CASE("Tensor2 identity trace")
{
    auto I = fall_n::math::Tensor2<3>::identity();
    CHECK(approx(I.trace(), 3.0));
    CHECK(approx(I.determinant(), 1.0));
}

TEST_CASE("Tensor2 inverse")
{
    // F = simple shear: F = I + γ e1⊗e2 with γ = 0.3
    auto F = fall_n::math::Tensor2<3>::identity();
    F(0, 1) = 0.3;

    auto Finv = F.inverse();
    auto product = F.dot(Finv); // should be I

    CHECK(product.is_close(fall_n::math::Tensor2<3>::identity(), 1e-12));
}

TEST_CASE("Tensor2 transpose")
{
    fall_n::math::Tensor2<3> A;
    A(0, 1) = 1.0;
    A(1, 0) = 2.0;
    A(0, 2) = 3.0;
    A(2, 0) = 4.0;
    auto At = A.transpose();
    CHECK((approx(At(0, 1), 2.0) && approx(At(1, 0), 1.0)));
    CHECK((approx(At(0, 2), 4.0) && approx(At(2, 0), 3.0)));
}

TEST_CASE("Tensor2 double contraction")
{
    auto I = fall_n::math::Tensor2<3>::identity();
    // I : I = δ_ij δ_ij = dim = 3
    CHECK(approx(I.double_contract(I), 3.0));

    fall_n::math::Tensor2<3> A;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            A(i, j) = static_cast<double>(i * 3 + j + 1);

    // A:A = Σ a_ij^2 = 1+4+9+16+25+36+49+64+81 = 285
    CHECK(approx(A.double_contract(A), 285.0));
}

TEST_CASE("Tensor2 symmetric and skew decomposition")
{
    fall_n::math::Tensor2<3> A;
    A(0, 1) = 3.0;
    A(1, 0) = 1.0;
    A(0, 2) = 5.0;
    A(2, 0) = 2.0;
    A(1, 2) = 4.0;
    A(2, 1) = 6.0;

    auto S = A.symmetric_part();
    auto W = A.skew_part();
    auto sum = S + W;
    CHECK(sum.is_close(A, 1e-14));

    // sym is symmetric
    CHECK(S.is_close(S.transpose(), 1e-14));
    // skw is skew-symmetric
    CHECK(W.is_close(W.transpose() * (-1.0), 1e-14));
}

TEST_CASE("Tensor2 invariants")
{
    // Matrix with known eigenvalues: diag(2, 3, 5)
    fall_n::math::Tensor2<3> A;
    A(0, 0) = 2.0;
    A(1, 1) = 3.0;
    A(2, 2) = 5.0;

    // I1 = 2+3+5 = 10
    CHECK(approx(A.I1(), 10.0));
    // I2 = 2*3 + 3*5 + 2*5 = 6+15+10 = 31
    CHECK(approx(A.I2(), 31.0));
    // I3 = 2*3*5 = 30
    CHECK(approx(A.I3(), 30.0));
}

TEST_CASE("Tensor2 deviatoric")
{
    auto A = fall_n::math::Tensor2<3>::identity() * 6.0; // 6I → tr = 18
    auto devA = A.deviatoric();
    // dev(αI) = αI - (α·dim/dim)I = 0
    CHECK(devA.is_close(fall_n::math::Tensor2<3>::zero(), 1e-14));

    fall_n::math::Tensor2<3> B;
    B(0, 0) = 1.0;
    B(1, 1) = 2.0;
    B(2, 2) = 3.0;
    auto devB = B.deviatoric();
    // tr(dev(B)) = 0
    CHECK(approx(devB.trace(), 0.0));
}

TEST_CASE("Tensor2 dyadic")
{
    Eigen::Vector3d a{1.0, 0.0, 0.0};
    Eigen::Vector3d b{0.0, 1.0, 0.0};
    auto ab = fall_n::math::Tensor2<3>::dyadic(a, b);
    // Only (0,1) should be 1
    CHECK(approx(ab(0, 1), 1.0));
    CHECK(approx(ab(1, 0), 0.0));
    CHECK(approx(ab.trace(), 0.0));
}

// =============================================================================
//  SymmetricTensor2 tests
// =============================================================================

TEST_CASE("symmetric Tensor2 Voigt mapping")
{
    // 3D: verify that the Voigt index map is consistent
    using ST = fall_n::math::SymmetricTensor2<3>;

    // Diagonal: (0,0)→0, (1,1)→1, (2,2)→2
    CHECK(ST::voigt_index(0, 0) == 0);
    CHECK(ST::voigt_index(1, 1) == 1);
    CHECK(ST::voigt_index(2, 2) == 2);

    // Off-diagonal: (1,2)→3, (0,2)→4, (0,1)→5
    CHECK(ST::voigt_index(1, 2) == 3);
    CHECK(ST::voigt_index(0, 2) == 4);
    CHECK(ST::voigt_index(0, 1) == 5);

    // Symmetry: (i,j) == (j,i)
    CHECK(ST::voigt_index(2, 1) == 3);
    CHECK(ST::voigt_index(2, 0) == 4);
    CHECK(ST::voigt_index(1, 0) == 5);
}

TEST_CASE("symmetric Tensor2 multi-index subscript")
{
    // C++23 T[i,j] — zero-cost matrix view over Voigt storage
    fall_n::math::SymmetricTensor2<3> T(1.0, 2.0, 3.0, 0.4, 0.5, 0.6);

    // Read: diagonal entries match Voigt components 0,1,2
    CHECK(approx(T[0, 0], 1.0));
    CHECK(approx(T[1, 1], 2.0));
    CHECK(approx(T[2, 2], 3.0));

    // Read: off-diagonal (symmetric access)
    CHECK(approx(T[1, 2], T[2, 1]));
    CHECK(approx(T[0, 2], 0.5));
    CHECK(approx(T[0, 1], 0.6));

    // Write through T[i,j] — modifies the underlying Voigt component
    T[0, 1] = 9.9;
    CHECK(approx(T[0, 1], 9.9));
    CHECK(approx(T[1, 0], 9.9)); // same component
    CHECK(approx(T[5], 9.9));    // Voigt index 5

    // 2D
    fall_n::math::SymmetricTensor2<2> S(10.0, 20.0, 5.0);
    CHECK(approx(S[0, 0], 10.0));
    CHECK(approx(S[1, 1], 20.0));
    CHECK(approx(S[0, 1], 5.0));
    CHECK(approx(S[1, 0], 5.0));
}

TEST_CASE("subscript and matrix access agree")
{
    // T[i,j] must agree with matrix()(i,j) for ALL entries of a general tensor
    fall_n::math::SymmetricTensor2<3> T(6.0, 3.0, 5.0, 0.4, 0.7, 1.2);
    auto M = T.matrix();

    bool all_ok = true;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            if (!approx(T[i, j], M(i, j)))
                all_ok = false;

    CHECK(all_ok);
}

TEST_CASE("subscript builds a tensor from scratch")
{
    // Build a tensor entirely through T[i,j] writes
    fall_n::math::SymmetricTensor2<3> sigma; // zero

    // Uniaxial stress σ₁₁ = 250 MPa
    sigma[0, 0] = 250.0;

    CHECK(approx(sigma[0, 0], 250.0));
    CHECK(approx(sigma[1, 1], 0.0));
    CHECK(approx(sigma[2, 2], 0.0));
    CHECK(approx(sigma.trace(), 250.0));
    CHECK(approx(fall_n::math::von_mises(sigma), 250.0, 1e-8));

    // Then add shear: σ₁₂ = 50  (through [1,0] → same as [0,1])
    sigma[1, 0] = 50.0;
    CHECK(approx(sigma[0, 1], 50.0));
    CHECK(approx(sigma[5], 50.0));

    // von Mises with shear: σ_eq = √(σ₁₁² + 3·σ₁₂²)  for this state
    double vm_expected = std::sqrt(250.0 * 250.0 + 3.0 * 50.0 * 50.0);
    CHECK(approx(fall_n::math::von_mises(sigma), vm_expected, 1e-8));
}

TEST_CASE("subscript double contraction by hand")
{
    // Compute σ:ε manually via T[i,j] loops and compare to double_contract()
    fall_n::math::SymmetricTensor2<3> sigma(100.0, 200.0, 300.0, 10.0, 20.0, 30.0);
    fall_n::math::SymmetricTensor2<3> eps(0.001, 0.002, 0.003, 0.0001, 0.0002, 0.0003);

    // Manual: σ:ε = Σ_ij σ_ij ε_ij  (full double sum, using symmetry)
    double manual = 0.0;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            manual += sigma[i, j] * eps[i, j];

    double voigt_result = sigma.double_contract(eps);
    CHECK(approx(manual, voigt_result));
}

TEST_CASE("subscript trace by hand")
{
    fall_n::math::SymmetricTensor2<3> T(7.0, 11.0, 13.0, 0.5, 0.3, 0.1);

    double manual_trace = T[0, 0] + T[1, 1] + T[2, 2];
    CHECK(approx(manual_trace, T.trace()));
}

TEST_CASE("subscript determinant by hand")
{
    // det(T) via Sarrus rule using T[i,j]
    fall_n::math::SymmetricTensor2<3> T(4.0, 5.0, 6.0, 0.3, 0.2, 0.1);

    double manual_det = T[0, 0] * (T[1, 1] * T[2, 2] - T[1, 2] * T[2, 1]) -
                        T[0, 1] * (T[1, 0] * T[2, 2] - T[1, 2] * T[2, 0]) +
                        T[0, 2] * (T[1, 0] * T[2, 1] - T[1, 1] * T[2, 0]);

    CHECK(approx(manual_det, T.determinant()));
}

TEST_CASE("subscript inverse verification")
{
    // Build T via [i,j], invert, verify T·T⁻¹ = I through [i,j]
    fall_n::math::SymmetricTensor2<3> T;
    T[0, 0] = 10.0;
    T[1, 1] = 8.0;
    T[2, 2] = 6.0;
    T[0, 1] = 1.0;
    T[0, 2] = 0.5;
    T[1, 2] = 0.3;

    auto Tinv = T.inverse();

    // Multiply via [i,j] loops:  (T·T⁻¹)_ij = Σ_k T[i,k] * T⁻¹[k,j]
    bool ok = true;
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < 3; ++k)
                sum += T[i, k] * Tinv[k, j];
            double expected = (i == j) ? 1.0 : 0.0;
            if (!approx(sum, expected, 1e-10))
                ok = false;
        }
    }
    CHECK(ok);
}

TEST_CASE("subscript construction of a strain from F")
{
    // Manually compute Green-Lagrange E = ½(FᵀF − I) using [i,j]
    // and compare to strain::green_lagrange()
    auto F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.3;
    F(0, 1) = 0.1;
    F(1, 1) = 0.95;
    F(2, 2) = 1.05;

    // Manual: E_ij = ½(Σ_k F_ki F_kj − δ_ij)
    fall_n::math::SymmetricTensor2<3> E_manual;
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = i; j < 3; ++j) {
            double FtF_ij = 0.0;
            for (std::size_t k = 0; k < 3; ++k)
                FtF_ij += F(k, i) * F(k, j);
            double delta = (i == j) ? 1.0 : 0.0;
            E_manual[i, j] = 0.5 * (FtF_ij - delta);
        }
    }

    auto E_func = fall_n::math::green_lagrange(F);
    CHECK(E_manual.is_close(E_func, 1e-12));
}

TEST_CASE("subscript writes enforce symmetry")
{
    // Writing through [1,2] must be readable through [2,1]
    // (they share the same Voigt slot)
    fall_n::math::SymmetricTensor2<3> T;

    // Write every off-diagonal through the upper-triangle index
    T[0, 1] = 1.1;
    T[0, 2] = 2.2;
    T[1, 2] = 3.3;

    // Read through the transposed index
    CHECK(approx(T[1, 0], 1.1));
    CHECK(approx(T[2, 0], 2.2));
    CHECK(approx(T[2, 1], 3.3));

    // Then overwrite through lower-triangle and verify via upper
    T[2, 0] = 7.7;
    CHECK(approx(T[0, 2], 7.7));
}

TEST_CASE("subscript 2D strain workflow")
{
    // 2D plane-strain workflow entirely through [i,j]
    fall_n::math::Tensor2<2> F = fall_n::math::Tensor2<2>::identity();
    F(0, 0) = 1.1;
    F(0, 1) = 0.05;
    F(1, 1) = 0.98;

    // Manual E_GL in 2D
    fall_n::math::SymmetricTensor2<2> E;
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = i; j < 2; ++j) {
            double FtF = 0.0;
            for (std::size_t k = 0; k < 2; ++k)
                FtF += F(k, i) * F(k, j);
            E[i, j] = 0.5 * (FtF - ((i == j) ? 1.0 : 0.0));
        }
    }

    auto E_ref = fall_n::math::green_lagrange(F);
    CHECK(E.is_close(E_ref, 1e-12));

    // Apply isotropic tangent via [i,j] loop: σ_IJ = Σ_KL C_Voigt(I,K) · ε_Voigt(K)
    // Instead: just verify trace of E through [i,j]
    double tr = E[0, 0] + E[1, 1];
    CHECK(approx(tr, E.trace()));
}

TEST_CASE("subscript 1D")
{
    // 1D: only T[0,0]
    fall_n::math::SymmetricTensor2<1> T(5.0);
    CHECK(approx(T[0, 0], 5.0));
    T[0, 0] = 42.0;
    CHECK(approx(T[0, 0], 42.0));
    CHECK(approx(T[0], 42.0));
}

TEST_CASE("subscript Cauchy stress transformation")
{
    // Build S (2nd PK) through [i,j], push-forward to σ, verify σ[i,j] symmetry
    fall_n::math::SymmetricTensor2<3> S;
    S[0, 0] = 100.0;
    S[1, 1] = 200.0;
    S[2, 2] = 150.0;
    S[0, 1] = 30.0;
    S[0, 2] = 20.0;
    S[1, 2] = 10.0;

    auto F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.2;
    F(0, 1) = 0.15;
    F(1, 1) = 0.9;
    F(2, 2) = 1.1;

    auto sigma = fall_n::math::cauchy_stress(S, F);

    // Verify Cauchy symmetry through [i,j]
    bool sym_ok = true;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = i + 1; j < 3; ++j)
            if (!approx(sigma[i, j], sigma[j, i]))
                sym_ok = false;

    CHECK(sym_ok);

    // Verify trace via [i,j] matches .trace()
    double tr = sigma[0, 0] + sigma[1, 1] + sigma[2, 2];
    CHECK(approx(tr, sigma.trace()));
}

TEST_CASE("symmetric Tensor2 identity")
{
    auto I = fall_n::math::SymmetricTensor2<3>::identity();
    CHECK(approx(I.trace(), 3.0));
    CHECK(approx(I.determinant(), 1.0));
    CHECK(approx(I.I1(), 3.0));
    CHECK(approx(I.I2(), 3.0));
    CHECK(approx(I.I3(), 1.0));
}

TEST_CASE("symmetric Tensor2 matrix round trip")
{
    // Create a SymmetricTensor2 from components
    fall_n::math::SymmetricTensor2<3> S(1.0, 2.0, 3.0, 0.4, 0.5, 0.6);

    // Convert to full matrix
    auto M = S.matrix();

    // Verify symmetry
    CHECK(approx(M(0, 1), M(1, 0)));
    CHECK(approx(M(0, 2), M(2, 0)));
    CHECK(approx(M(1, 2), M(2, 1)));

    // Roundtrip: matrix → SymmetricTensor2 → matrix
    fall_n::math::SymmetricTensor2<3> S2{fall_n::math::Tensor2<3>{M}};
    CHECK(S.is_close(S2, 1e-14));
}

TEST_CASE("symmetric Tensor2 double contraction")
{
    auto I = fall_n::math::SymmetricTensor2<3>::identity();
    // I : I = δ_ij δ_ij = 3
    CHECK(approx(I.double_contract(I), 3.0));

    // Stress:strain product
    fall_n::math::SymmetricTensor2<3> sigma(100.0, 200.0, 300.0, 10.0, 20.0, 30.0);
    fall_n::math::SymmetricTensor2<3> eps(0.001, 0.002, 0.003, 0.0001, 0.0002, 0.0003);

    // σ:ε = Σ_diag σ_k ε_k + 2·Σ_offdiag σ_k ε_k
    double expected =
        100 * 0.001 + 200 * 0.002 + 300 * 0.003 + 2 * (10 * 0.0001 + 20 * 0.0002 + 30 * 0.0003);
    CHECK(approx(sigma.double_contract(eps), expected));
}

TEST_CASE("symmetric Tensor2 engineering Voigt")
{
    fall_n::math::SymmetricTensor2<3> eps(0.001, 0.002, 0.003, 0.004, 0.005, 0.006);

    auto eng = eps.voigt_engineering();
    // Diagonal unchanged
    CHECK((approx(eng[0], 0.001) && approx(eng[1], 0.002) && approx(eng[2], 0.003)));
    // Off-diagonal doubled
    CHECK((approx(eng[3], 0.008) && approx(eng[4], 0.010) && approx(eng[5], 0.012)));

    // Set from engineering → back to tensor
    fall_n::math::SymmetricTensor2<3> eps2;
    eps2.set_voigt_engineering(eng);
    CHECK(eps.is_close(eps2, 1e-15));
}

TEST_CASE("symmetric Tensor2 invariants")
{
    // T = diag(2, 3, 5)  → known eigenvalues
    fall_n::math::SymmetricTensor2<3> T(2.0, 3.0, 5.0, 0.0, 0.0, 0.0);

    CHECK(approx(T.I1(), 10.0));
    CHECK(approx(T.I2(), 31.0));
    CHECK(approx(T.I3(), 30.0));
}

TEST_CASE("symmetric Tensor2 deviatoric")
{
    fall_n::math::SymmetricTensor2<3> T(4.0, 5.0, 6.0, 1.0, 2.0, 3.0);
    auto devT = T.deviatoric();
    // tr(dev(T)) = 0
    CHECK(approx(devT.trace(), 0.0, 1e-14));

    // dev(T) + sph(T) = T
    auto sphT = T.spherical();
    auto sum = devT + sphT;
    CHECK(sum.is_close(T, 1e-14));
}

TEST_CASE("symmetric Tensor2 spectral decomposition")
{
    // Diagonal tensor: eigenvalues are the diagonal entries
    fall_n::math::SymmetricTensor2<3> D(2.0, 3.0, 5.0, 0.0, 0.0, 0.0);

    auto evals = D.eigenvalues();
    // Eigenvalues in ascending order: 2, 3, 5
    CHECK(approx(evals[0], 2.0));
    CHECK(approx(evals[1], 3.0));
    CHECK(approx(evals[2], 5.0));
}

TEST_CASE("symmetric Tensor2 tensor functions")
{
    // T = diag(4, 9, 16)  → known spectral form
    fall_n::math::SymmetricTensor2<3> T(4.0, 9.0, 16.0, 0.0, 0.0, 0.0);

    // sqrt(T) = diag(2, 3, 4)
    auto sqrt_T = T.sqrt();
    CHECK((approx(sqrt_T(0, 0), 2.0) && approx(sqrt_T(1, 1), 3.0) && approx(sqrt_T(2, 2), 4.0) &&
           approx(sqrt_T(0, 1), 0.0, 1e-12)));

    // log(T) = diag(ln4, ln9, ln16)
    auto logT = T.log();
    CHECK((approx(logT(0, 0), std::log(4.0)) && approx(logT(1, 1), std::log(9.0)) &&
           approx(logT(2, 2), std::log(16.0))));

    // exp(log(T)) ≈ T
    auto exp_log_T = logT.exp();
    CHECK(exp_log_T.is_close(T, 1e-10));

    // sqrt(T)² ≈ T
    fall_n::math::SymmetricTensor2<3> sqrt_T_sq{
        fall_n::math::Tensor2<3>{sqrt_T.matrix() * sqrt_T.matrix()}};
    CHECK(sqrt_T_sq.is_close(T, 1e-10));

    // pow(T, 0.5) ≈ sqrt(T)
    auto pow_half = T.pow(0.5);
    CHECK(pow_half.is_close(sqrt_T, 1e-10));
}

TEST_CASE("symmetric Tensor2 inverse closed form")
{
    // ── Diagonal tensor: easy to verify ──
    fall_n::math::SymmetricTensor2<3> D(2.0, 4.0, 5.0, 0.0, 0.0, 0.0);
    auto Dinv = D.inverse();
    CHECK(approx(Dinv(0, 0), 0.5));
    CHECK(approx(Dinv(1, 1), 0.25));
    CHECK(approx(Dinv(2, 2), 0.2));
    CHECK(approx(Dinv(0, 1), 0.0, 1e-14));

    // ── Full tensor with shear: T · T⁻¹ = I ──
    fall_n::math::SymmetricTensor2<3> S(6.0, 3.0, 5.0, 0.4, 0.7, 1.2);
    auto Sinv = S.inverse();
    // Evaluate into a concrete matrix: S.matrix()/Sinv.matrix() are temporaries,
    // so an `auto` Eigen product would hold dangling references to them.
    Eigen::Matrix3d product_mat = S.matrix() * Sinv.matrix();
    auto I3 = Eigen::Matrix3d::Identity();
    CHECK((product_mat - I3).norm() < 1e-10);

    // ── 2D: T·T⁻¹ = I ──
    fall_n::math::SymmetricTensor2<2> T2(3.0, 7.0, 1.5);
    auto T2_inv = T2.inverse();
    Eigen::Matrix2d prod2 = T2.matrix() * T2_inv.matrix();
    auto I2 = Eigen::Matrix2d::Identity();
    CHECK((prod2 - I2).norm() < 1e-10);

    // ── 1D ──
    fall_n::math::SymmetricTensor2<1> T1(4.0);
    auto T1_inv = T1.inverse();
    CHECK(approx(T1_inv[0], 0.25));
}

// =============================================================================
//  Tensor4 tests
// =============================================================================

TEST_CASE("Tensor4 isotropic elasticity")
{
    // Steel-like: E = 200 GPa, ν = 0.3
    double E = 200.0e3;
    double nu = 0.3;
    auto C = fall_n::math::Tensor4<3>::isotropic(E, nu);

    double lambda = E * nu / ((1 + nu) * (1 - 2 * nu));
    double mu = E / (2 * (1 + nu));

    // Check diagonal
    CHECK(approx(C(0, 0), lambda + 2 * mu));
    CHECK(approx(C(1, 1), lambda + 2 * mu));
    CHECK(approx(C(2, 2), lambda + 2 * mu));

    // Check off-diagonal (normal-normal)
    CHECK(approx(C(0, 1), lambda));
    CHECK(approx(C(0, 2), lambda));

    // Check shear
    CHECK(approx(C(3, 3), mu));
    CHECK(approx(C(4, 4), mu));
    CHECK(approx(C(5, 5), mu));

    // Major symmetry
    CHECK(C.has_major_symmetry());
}

TEST_CASE("Tensor4 contraction")
{
    // C : ε  (uniaxial strain in x-direction)
    double E = 200.0e3;
    double nu = 0.3;
    auto C = fall_n::math::Tensor4<3>::isotropic(E, nu);

    // Pure uniaxial strain: ε₁₁ = 0.001, rest = 0
    fall_n::math::SymmetricTensor2<3> eps(0.001, 0.0, 0.0, 0.0, 0.0, 0.0);
    auto sigma = C.contract(eps);

    double lambda = E * nu / ((1 + nu) * (1 - 2 * nu));
    double mu = E / (2 * (1 + nu));

    // σ₁₁ = (λ + 2μ) ε₁₁
    CHECK(approx(sigma(0, 0), (lambda + 2 * mu) * 0.001));
    // σ₂₂ = λ ε₁₁
    CHECK(approx(sigma(1, 1), lambda * 0.001));
    // σ₃₃ = λ ε₁₁
    CHECK(approx(sigma(2, 2), lambda * 0.001));
    // σ₂₃ = 0
    CHECK(approx(sigma(1, 2), 0.0));
}

TEST_CASE("Tensor4 contraction with shear")
{
    // Simple shear ε₁₂ = ε₂₁ = γ/2 with γ = 0.002: σ₁₂ = 2μ ε₁₂ = μγ, no normal stress
    const double E = 200.0e3;
    const double nu = 0.3;
    const double mu = E / (2 * (1 + nu));
    const auto C = fall_n::math::Tensor4<3>::isotropic(E, nu);

    fall_n::math::SymmetricTensor2<3> eps;
    eps[0, 1] = 0.001;
    const auto sigma = C.contract(eps);
    CHECK(approx(sigma(0, 1), 2.0 * mu * 0.001));
    CHECK(approx(sigma(1, 0), 2.0 * mu * 0.001));
    CHECK(approx(sigma(0, 0), 0.0));
    CHECK(approx(sigma(1, 2), 0.0));

    // the same strain through the engineering Voigt product
    const auto direct = (C.matrix() * eps.voigt_engineering()).eval();
    const auto k = fall_n::math::SymmetricTensor2<3>::voigt_index(0, 1);
    CHECK(approx(sigma.voigt()[k], direct[k]));

    // the symmetric identity maps a tensor with shear onto itself
    fall_n::math::SymmetricTensor2<3> T(1.0, 2.0, 3.0, 0.5, 0.3, 0.1);
    const auto Isym_T = fall_n::math::Tensor4<3>::symmetric_identity().contract(T);
    CHECK(Isym_T.is_close(T, 1e-14));
    const auto devT = fall_n::math::Tensor4<3>::deviatoric_projector().contract(T);
    CHECK(devT.is_close(T.deviatoric(), 1e-14));
}

TEST_CASE("Tensor4 identity tensors")
{
    auto Isym = fall_n::math::Tensor4<3>::symmetric_identity();
    auto Ivol = fall_n::math::Tensor4<3>::volumetric_projector();
    auto Idev = fall_n::math::Tensor4<3>::deviatoric_projector();

    // Isym acting on identity: Isym : I = I
    auto I = fall_n::math::SymmetricTensor2<3>::identity();
    auto IonI = Isym.contract(I);
    CHECK(IonI.is_close(I, 1e-14));

    // Ivol : T = (1/3)tr(T) I
    fall_n::math::SymmetricTensor2<3> T(1.0, 2.0, 3.0, 0.0, 0.0, 0.0);
    auto volT = Ivol.contract(T);
    auto expected_sph = T.spherical();
    CHECK(volT.is_close(expected_sph, 1e-14));

    // Idev : T = dev(T)
    auto devT_proj = Idev.contract(T);
    auto devT = T.deviatoric();
    CHECK(devT_proj.is_close(devT, 1e-14));
}

TEST_CASE("Tensor4 outer product")
{
    auto I = fall_n::math::SymmetricTensor2<3>::identity();
    auto IoI = fall_n::math::outer_product(I, I);

    // I⊗I acting on T gives tr(T)·I
    fall_n::math::SymmetricTensor2<3> T(1.0, 2.0, 3.0, 0.5, 0.3, 0.1);
    auto result = IoI.contract(T);
    auto expected = I * T.trace(); // tr(T) * I
    CHECK(result.is_close(expected, 1e-12));
}

// =============================================================================
//  TensorOperations tests
// =============================================================================

TEST_CASE("polar decomposition pure rotation")
{
    // Pure rotation by 45° around z-axis
    double theta = std::numbers::pi / 4.0;
    fall_n::math::Tensor2<3> R_ref = fall_n::math::Tensor2<3>::identity();
    R_ref(0, 0) = std::cos(theta);
    R_ref(0, 1) = -std::sin(theta);
    R_ref(1, 0) = std::sin(theta);
    R_ref(1, 1) = std::cos(theta);

    // For pure rotation: F = R, U = I, V = I
    auto [R, U, V] = fall_n::math::polar_decompose(R_ref);

    CHECK(R.is_close(R_ref, 1e-10));
    CHECK(U.is_close(fall_n::math::SymmetricTensor2<3>::identity(), 1e-10));
    CHECK(V.is_close(fall_n::math::SymmetricTensor2<3>::identity(), 1e-10));
}

TEST_CASE("polar decomposition stretch")
{
    // Pure stretch: F = diag(2, 3, 1)  → U = F, R = I
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 2.0;
    F(1, 1) = 3.0;

    auto [R, U, V] = fall_n::math::polar_decompose(F);

    CHECK(R.is_close(fall_n::math::Tensor2<3>::identity(), 1e-10));

    fall_n::math::SymmetricTensor2<3> U_expected(2.0, 3.0, 1.0, 0.0, 0.0, 0.0);
    CHECK(U.is_close(U_expected, 1e-10));
}

TEST_CASE("polar decomposition general")
{
    // General F: rotation + stretch
    double theta = 0.5; // rad
    fall_n::math::Tensor2<3> R_pure = fall_n::math::Tensor2<3>::identity();
    R_pure(0, 0) = std::cos(theta);
    R_pure(0, 1) = -std::sin(theta);
    R_pure(1, 0) = std::sin(theta);
    R_pure(1, 1) = std::cos(theta);

    fall_n::math::Tensor2<3> U_pure = fall_n::math::Tensor2<3>::identity();
    U_pure(0, 0) = 1.5;
    U_pure(1, 1) = 2.0;

    fall_n::math::Tensor2<3> F{(R_pure.matrix() * U_pure.matrix()).eval()};

    auto [R, U, V] = fall_n::math::polar_decompose(F);

    // Verify F = R·U
    auto F_reconstructed = fall_n::math::Tensor2<3>{(R.matrix() * U.matrix()).eval()};
    CHECK(F_reconstructed.is_close(F, 1e-10));

    // R should be orthogonal: RᵀR = I
    auto RtR = fall_n::math::Tensor2<3>{(R.matrix().transpose() * R.matrix()).eval()};
    CHECK(RtR.is_close(fall_n::math::Tensor2<3>::identity(), 1e-10));

    // det(R) ≈ 1
    CHECK(approx(R.determinant(), 1.0, 1e-10));
}

TEST_CASE("polar decomposition 2D")
{
    // 2D: rotation by 30° + stretch
    double theta = std::numbers::pi / 6.0;
    fall_n::math::Tensor2<2> R2 = fall_n::math::Tensor2<2>::identity();
    R2(0, 0) = std::cos(theta);
    R2(0, 1) = -std::sin(theta);
    R2(1, 0) = std::sin(theta);
    R2(1, 1) = std::cos(theta);

    fall_n::math::Tensor2<2> U2 = fall_n::math::Tensor2<2>::identity();
    U2(0, 0) = 1.3;
    U2(1, 1) = 0.8;

    fall_n::math::Tensor2<2> F{(R2.matrix() * U2.matrix()).eval()};
    auto [R, U, V] = fall_n::math::polar_decompose(F);

    auto F_rec = fall_n::math::Tensor2<2>{(R.matrix() * U.matrix()).eval()};
    CHECK(F_rec.is_close(F, 1e-10));
    CHECK(approx(R.determinant(), 1.0, 1e-10));
}

TEST_CASE("push-forward and pull-back round trip")
{
    // Define a deformation gradient (simple shear + stretch)
    auto F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.2;
    F(0, 1) = 0.3;
    F(1, 1) = 0.9;
    F(2, 2) = 1.1;

    // Arbitrary S (2nd PK)
    fall_n::math::SymmetricTensor2<3> S(100.0, 200.0, 150.0, 10.0, 20.0, 30.0);

    // Push forward: S → σ → pull back → S'
    auto sigma = fall_n::math::cauchy_stress(S, F);
    auto S_back = fall_n::math::second_piola(sigma, F);

    CHECK(S.is_close(S_back, 1e-8));
}

// =============================================================================
//  Strain measure tests
// =============================================================================

TEST_CASE("Green-Lagrange strain of the identity")
{
    // F = I → E_GL = 0
    auto F = fall_n::math::Tensor2<3>::identity();
    auto E = fall_n::math::green_lagrange(F);
    CHECK(E.is_close(fall_n::math::SymmetricTensor2<3>::zero(), 1e-14));
}

TEST_CASE("Green-Lagrange strain in uniaxial stretch")
{
    // Uniaxial stretch: F = diag(λ, 1, 1)  → E₁₁ = ½(λ²-1)
    double lam = 1.3;
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lam;

    auto E = fall_n::math::green_lagrange(F);
    CHECK(approx(E(0, 0), 0.5 * (lam * lam - 1.0)));
    CHECK(approx(E(1, 1), 0.0));
    CHECK(approx(E(2, 2), 0.0));
}

TEST_CASE("Hencky strain in uniaxial stretch")
{
    // Uniaxial stretch: E_H = ½ ln(C) with C = diag(λ², 1, 1)
    double lam = 1.5;
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lam;

    auto E_H = fall_n::math::hencky(F);
    CHECK(approx(E_H(0, 0), std::log(lam), 1e-10));
    CHECK(approx(E_H(1, 1), 0.0, 1e-10));
}

TEST_CASE("Hencky strain of the identity")
{
    auto F = fall_n::math::Tensor2<3>::identity();
    auto E_H = fall_n::math::hencky(F);
    CHECK(E_H.is_close(fall_n::math::SymmetricTensor2<3>::zero(), 1e-12));
}

TEST_CASE("Seth-Hill family recovers Green-Lagrange")
{
    // m=1 → Green-Lagrange
    double lam = 1.4;
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lam;
    F(1, 1) = 0.9;
    F(2, 2) = 1.1;

    auto E_GL = fall_n::math::green_lagrange(F);
    auto E_SH1 = fall_n::math::seth_hill(F, 1.0);

    CHECK(E_SH1.is_close(E_GL, 1e-10));
}

TEST_CASE("Seth-Hill family recovers Hencky")
{
    // m → 0 → Hencky
    double lam = 1.3;
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lam;
    F(1, 1) = 0.8;
    F(2, 2) = 1.2;

    auto E_H = fall_n::math::hencky(F);
    auto E_SH0 = fall_n::math::seth_hill(F, 0.0); // triggers logarithmic branch

    CHECK(E_SH0.is_close(E_H, 1e-10));
}

TEST_CASE("Biot strain")
{
    // Biot: E_B = U - I.  For F = diag(λ, 1, 1), U = diag(λ, 1, 1)
    double lam = 1.4;
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = lam;

    auto E_B = fall_n::math::biot(F);
    CHECK(approx(E_B(0, 0), lam - 1.0, 1e-10));
    CHECK(approx(E_B(1, 1), 0.0, 1e-10));
}

TEST_CASE("Almansi strain of the identity")
{
    auto F = fall_n::math::Tensor2<3>::identity();
    auto e = fall_n::math::almansi(F);
    CHECK(e.is_close(fall_n::math::SymmetricTensor2<3>::zero(), 1e-14));
}

TEST_CASE("infinitesimal strain for a small deformation")
{
    // Small deformation: F = I + ε∇u  with ∇u = [[0, 0.001], [-0.001, 0]]   (2D)
    fall_n::math::Tensor2<2> F = fall_n::math::Tensor2<2>::identity();
    F(0, 1) = 0.001;
    F(1, 0) = -0.001;

    auto eps = fall_n::math::infinitesimal(F);
    // ε = sym(∇u) → ε₁₂ = 0 (pure rotation)
    CHECK(eps.is_close(fall_n::math::SymmetricTensor2<2>::zero(), 1e-14));

    // Then add an actual strain
    fall_n::math::Tensor2<2> F2 = fall_n::math::Tensor2<2>::identity();
    F2(0, 0) = 1.001;
    F2(1, 1) = 0.999;

    auto eps2 = fall_n::math::infinitesimal(F2);
    CHECK(approx(eps2(0, 0), 0.001));
    CHECK(approx(eps2(1, 1), -0.001));
}

TEST_CASE("all strain measures converge for small F")
{
    // For F ≈ I + ε∇u with small ε, all strain measures should agree
    double eps_val = 1e-6;
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.0 + eps_val;
    F(1, 1) = 1.0 - 0.5 * eps_val;
    F(2, 2) = 1.0 - 0.5 * eps_val;

    auto inf = fall_n::math::infinitesimal(F);
    auto gl = fall_n::math::green_lagrange(F);
    auto hn = fall_n::math::hencky(F);
    auto bt = fall_n::math::biot(F);
    auto alm = fall_n::math::almansi(F);

    double tol = 1e-4; // Relative to eps_val², differences ~ eps_val²
    CHECK(gl.is_close(inf, tol));
    CHECK(hn.is_close(inf, tol));
    CHECK(bt.is_close(inf, tol));
    CHECK(alm.is_close(inf, tol));
}

// =============================================================================
//  Stress measure tests
// =============================================================================

TEST_CASE("Cauchy and second Piola-Kirchhoff round trip")
{
    auto F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.2;
    F(0, 1) = 0.1;
    F(1, 1) = 0.95;
    F(2, 2) = 1.05;

    fall_n::math::SymmetricTensor2<3> sigma(100.0, 50.0, 80.0, 5.0, 3.0, 7.0);

    auto S = fall_n::math::second_piola(sigma, F);
    auto sigma_back = fall_n::math::cauchy_stress(S, F);

    CHECK(sigma.is_close(sigma_back, 1e-8));
}

TEST_CASE("first Piola-Kirchhoff stress")
{
    auto F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 1.2;
    F(0, 1) = 0.15;

    fall_n::math::SymmetricTensor2<3> S(100.0, 200.0, 150.0, 10.0, 20.0, 30.0);

    auto P = fall_n::math::first_piola(S, F);
    // P = F · S
    auto P_expected = fall_n::math::Tensor2<3>{(F.matrix() * S.matrix()).eval()};
    CHECK(P.is_close(P_expected, 1e-10));

    // Roundtrip: P → S
    auto S_back = fall_n::math::second_piola(P, F);
    CHECK(S.is_close(S_back, 1e-8));
}

TEST_CASE("von Mises stress")
{
    // Uniaxial stress: σ = diag(σ₁₁, 0, 0)
    fall_n::math::SymmetricTensor2<3> sigma(100.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    double vm = fall_n::math::von_mises(sigma);
    // σ_eq = σ₁₁ for uniaxial
    CHECK(approx(vm, 100.0, 1e-8));

    // Pure hydrostatic: σ = p I  → von Mises = 0
    fall_n::math::SymmetricTensor2<3> hydro(100.0, 100.0, 100.0, 0.0, 0.0, 0.0);
    CHECK(approx(fall_n::math::von_mises(hydro), 0.0, 1e-10));
}

TEST_CASE("hydrostatic stress")
{
    fall_n::math::SymmetricTensor2<3> sigma(60.0, 90.0, 150.0, 0.0, 0.0, 0.0);
    double p = fall_n::math::mean_stress(sigma);
    CHECK(approx(p, (60.0 + 90.0 + 150.0) / 3.0));
}

TEST_CASE("Mandel stress for an isotropic state")
{
    // For isotropic materials: Mandel = C·S
    // Simple case: F = diag(2, 1, 1) → C = diag(4, 1, 1)
    fall_n::math::Tensor2<3> F = fall_n::math::Tensor2<3>::identity();
    F(0, 0) = 2.0;

    auto C = fall_n::math::right_cauchy_green(F);
    fall_n::math::SymmetricTensor2<3> S(100.0, 50.0, 50.0, 0.0, 0.0, 0.0);

    auto Tm = fall_n::math::mandel_stress(S, C);
    // Tm₁₁ = C₁₁·S₁₁ = 4·100 = 400
    CHECK(approx(Tm(0, 0), 400.0));
    // Tm₂₂ = C₂₂·S₂₂ = 1·50 = 50
    CHECK(approx(Tm(1, 1), 50.0));
}

// =============================================================================
//  2D specialisation tests
// =============================================================================

TEST_CASE("2D Green-Lagrange strain")
{
    fall_n::math::Tensor2<2> F = fall_n::math::Tensor2<2>::identity();
    F(0, 0) = 1.5;
    F(1, 1) = 0.8;

    auto E = fall_n::math::green_lagrange(F);
    CHECK(approx(E(0, 0), 0.5 * (1.5 * 1.5 - 1.0)));
    CHECK(approx(E(1, 1), 0.5 * (0.8 * 0.8 - 1.0)));
    CHECK(approx(E(0, 1), 0.0));
}

TEST_CASE("2D Voigt mapping")
{
    using ST = fall_n::math::SymmetricTensor2<2>;
    CHECK(ST::voigt_index(0, 0) == 0);
    CHECK(ST::voigt_index(1, 1) == 1);
    CHECK(ST::voigt_index(0, 1) == 2);
    CHECK(ST::voigt_index(1, 0) == 2);
}

TEST_CASE("2D isotropic Tensor4")
{
    // Plane strain-like: E=100, ν=0.25
    auto C = fall_n::math::Tensor4<2>::isotropic(100.0, 0.25);
    double lambda = 100.0 * 0.25 / ((1 + 0.25) * (1 - 0.5));
    double mu = 100.0 / (2 * 1.25);

    CHECK(approx(C(0, 0), lambda + 2 * mu));
    CHECK(approx(C(0, 1), lambda));
    CHECK(approx(C(2, 2), mu));
}
