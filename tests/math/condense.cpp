// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Unit tests for static condensation (condense, recover_internal) and the sparse Schur operator.
//
// All cases use block systems whose Schur complement and recovered DOFs can be
// computed by hand or by a direct solve of the full system.

#include <cmath>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "check.hh"
#include "doctest.h"

#include <fall_n/math/SchurWorkspace.hh>
#include <fall_n/math/condense.hh>

namespace {

// Largest |a(i, j) - b(i, j)| over all entries; NaN if any difference is NaN.
template <class A, class B>
double max_abs_difference(const A& a, const B& b)
{
    double worst = 0.0;
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
        for (Eigen::Index j = 0; j < a.cols(); ++j) {
            const double d = std::abs(a(i, j) - b(i, j));
            if (std::isnan(d))
                return d;
            worst = std::max(worst, d);
        }
    }
    return worst;
}

auto to_sparse(const Eigen::MatrixXd& A) -> Eigen::SparseMatrix<double>
{
    Eigen::SparseMatrix<double> sparse = A.sparseView(0.0, 0.0);
    sparse.makeCompressed();
    return sparse;
}

} // namespace

// Passes when |a - b| <= tol.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

// Passes when both operands have the same shape and every entry satisfies |a - b| <= tol.
#define CHECK_ENTRIES_WITHIN(A, B, tol)                                                            \
    do {                                                                                           \
        const auto& entries_a_ = (A);                                                              \
        const auto& entries_b_ = (B);                                                              \
        REQUIRE(entries_a_.rows() == entries_b_.rows());                                           \
        REQUIRE(entries_a_.cols() == entries_b_.cols());                                           \
        INFO(#A " vs " #B);                                                                        \
        CHECK(max_abs_difference(entries_a_, entries_b_) <= (tol));                                \
    } while (false)

// K = [ 4  1 | 2 ]     f = [ 10 ]
//     [ 1  3 | 1 ]         [  5 ]
//     [------+---]         [----]
//     [ 2  1 | 5 ]         [ 15 ]
//
// K_ii = [5],  K_ii⁻¹ = [0.2]
// K_ei·K_ii⁻¹·K_ie = [0.8  0.4; 0.4  0.2]
// K̂ = [4 1; 1 3] - [0.8 0.4; 0.4 0.2] = [3.2  0.6; 0.6  2.8]
// K_ei·K_ii⁻¹·f_i = [2 1]ᵀ·0.2·15 = [6 3]ᵀ
// f̂ = [10 5]ᵀ − [6 3]ᵀ = [4 2]ᵀ
TEST_CASE("3x3 system with two external DOFs condenses and recovers")
{
    Eigen::MatrixXd K(3, 3);
    // clang-format off: one matrix row per line
    K << 4, 1, 2,
         1, 3, 1,
         2, 1, 5;
    // clang-format on

    Eigen::VectorXd f(3);
    f << 10, 5, 15;

    auto cs = fall_n::math::condense(K, f, 2);

    Eigen::MatrixXd K_hat_expected(2, 2);
    // clang-format off: one matrix row per line
    K_hat_expected << 3.2, 0.6,
                      0.6, 2.8;
    // clang-format on

    Eigen::VectorXd f_hat_expected(2);
    f_hat_expected << 4.0, 2.0;

    constexpr double tol = 1e-12;

    CHECK_ENTRIES_WITHIN(cs.K_hat, K_hat_expected, tol);
    CHECK_ENTRIES_WITHIN(cs.f_hat, f_hat_expected, tol);

    // Solve K̂ · u_e = f̂, recover the internal DOFs and compare with a full solve.
    Eigen::VectorXd u_ext = cs.K_hat.ldlt().solve(cs.f_hat);
    Eigen::VectorXd u_int = fall_n::math::recover(cs, u_ext);
    Eigen::VectorXd u_full = K.ldlt().solve(f);

    CHECK_ENTRIES_WITHIN(u_ext, u_full.head(2), tol);
    CHECK_ENTRIES_WITHIN(u_int, u_full.tail(1), tol);
}

// Symmetric K with K_ii = I₂, so the Schur complement reduces to K̂ = K_ee − K_ei · K_ie.
TEST_CASE("4x4 system with identity internal block")
{
    Eigen::MatrixXd K(4, 4);
    // clang-format off: one matrix row per line
    K << 10,  2,   1,  0,
          2,  8,   0,  1,
          1,  0,   1,  0,
          0,  1,   0,  1;
    // clang-format on

    Eigen::VectorXd f(4);
    f << 5, 3, 1, 2;

    auto cs = fall_n::math::condense(K, f, 2);

    // K_ei = K_ie = I₂ and K_ii⁻¹ = I₂:
    // K̂ = [10 2; 2 8] - [1 0; 0 1] = [9 2; 2 7]
    Eigen::MatrixXd K_hat_expected(2, 2);
    // clang-format off: one matrix row per line
    K_hat_expected << 9, 2,
                      2, 7;
    // clang-format on

    // f̂ = [5 3]ᵀ - [1 2]ᵀ = [4 1]ᵀ
    Eigen::VectorXd f_hat_expected(2);
    f_hat_expected << 4, 1;

    constexpr double tol = 1e-12;

    CHECK_ENTRIES_WITHIN(cs.K_hat, K_hat_expected, tol);
    CHECK_ENTRIES_WITHIN(cs.f_hat, f_hat_expected, tol);

    // Full-system consistency
    Eigen::VectorXd u_ext = cs.K_hat.ldlt().solve(cs.f_hat);
    Eigen::VectorXd u_int = fall_n::math::recover(cs, u_ext);
    Eigen::VectorXd u_full = K.ldlt().solve(f);

    CHECK_ENTRIES_WITHIN(u_ext, u_full.head(2), tol);
    CHECK_ENTRIES_WITHIN(u_int, u_full.tail(2), tol);
}

// SPD 6x6 system with 4 external and 2 internal DOFs; condensation must
// reproduce the full solve.
TEST_CASE("6x6 system with a larger external block")
{
    // K = AᵀA + 5I is SPD.
    Eigen::MatrixXd A(6, 6);
    // clang-format off: one matrix row per line
    A << 2, 1, 0, 1, 0, 1,
         1, 3, 1, 0, 1, 0,
         0, 1, 4, 1, 0, 1,
         1, 0, 1, 5, 1, 0,
         0, 1, 0, 1, 6, 1,
         1, 0, 1, 0, 1, 7;
    // clang-format on

    Eigen::MatrixXd K = A.transpose() * A + 5.0 * Eigen::MatrixXd::Identity(6, 6);

    Eigen::VectorXd f(6);
    f << 1, 2, 3, 4, 5, 6;

    constexpr std::size_t n_ext = 4;

    auto cs = fall_n::math::condense(K, f, n_ext);

    Eigen::VectorXd u_ext = cs.K_hat.ldlt().solve(cs.f_hat);
    Eigen::VectorXd u_int = fall_n::math::recover(cs, u_ext);

    Eigen::VectorXd u_full = K.ldlt().solve(f);

    constexpr double tol = 1e-10;

    CHECK_ENTRIES_WITHIN(u_ext, u_full.head(n_ext), tol);
    CHECK_ENTRIES_WITHIN(u_int, u_full.tail(6 - n_ext), tol);

    // The reassembled solution satisfies K·u ≈ f.
    Eigen::VectorXd u_assembled(6);
    u_assembled << u_ext, u_int;
    Eigen::VectorXd residual = K * u_assembled - f;

    CHECK_WITHIN(residual.norm(), 0.0, tol);
}

TEST_CASE("stiffness-only overload condenses without a load vector")
{
    Eigen::MatrixXd K(3, 3);
    // clang-format off: one matrix row per line
    K << 4, 1, 2,
         1, 3, 1,
         2, 1, 5;
    // clang-format on

    auto cs = fall_n::math::condense(K, std::size_t{2});

    // Same K̂ as the 3x3 case
    Eigen::MatrixXd K_hat_expected(2, 2);
    // clang-format off: one matrix row per line
    K_hat_expected << 3.2, 0.6,
                      0.6, 2.8;
    // clang-format on

    CHECK_ENTRIES_WITHIN(cs.K_hat, K_hat_expected, 1e-12);
}

// The two random-matrix cases below draw from Eigen's unseeded generator, in this order.
TEST_CASE("condensation preserves symmetry")
{
    Eigen::MatrixXd A = Eigen::MatrixXd::Random(8, 8);
    Eigen::MatrixXd K = A.transpose() * A + 10.0 * Eigen::MatrixXd::Identity(8, 8);

    Eigen::VectorXd f = Eigen::VectorXd::Random(8);

    auto cs = fall_n::math::condense(K, f, 5);

    const double sym_error = (cs.K_hat - cs.K_hat.transpose()).norm();
    CHECK_WITHIN(sym_error, 0.0, 1e-12);
}

// 8x8 SPD system with 5 external and 3 internal DOFs: condense, solve, recover, check K·u = f.
TEST_CASE("8x8 round trip satisfies the full system")
{
    Eigen::MatrixXd A = Eigen::MatrixXd::Random(8, 8);
    Eigen::MatrixXd K = A.transpose() * A + 20.0 * Eigen::MatrixXd::Identity(8, 8);

    Eigen::VectorXd f = Eigen::VectorXd::Random(8);

    constexpr std::size_t n_ext = 5;

    auto cs = fall_n::math::condense(K, f, n_ext);
    Eigen::VectorXd u_ext = cs.K_hat.ldlt().solve(cs.f_hat);
    Eigen::VectorXd u_int = fall_n::math::recover(cs, u_ext);

    Eigen::VectorXd u(8);
    u << u_ext, u_int;

    Eigen::VectorXd residual = K * u - f;
    CHECK_WITHIN(residual.norm(), 0.0, 1e-9);
}

TEST_CASE("non-square stiffness throws")
{
    Eigen::MatrixXd K(3, 4);
    K.setZero();
    Eigen::VectorXd f(3);
    f.setZero();

    CHECK_THROWS_KIND(fall_n::math::condense(K, f, 2), fall_n::ErrorKind::usage);
}

TEST_CASE("load vector size mismatch throws")
{
    Eigen::MatrixXd K = Eigen::MatrixXd::Identity(4, 4);
    Eigen::VectorXd f(3);
    f.setZero();

    CHECK_THROWS_KIND(fall_n::math::condense(K, f, 2), fall_n::ErrorKind::usage);
}

TEST_CASE("zero external DOFs throws")
{
    Eigen::MatrixXd K = Eigen::MatrixXd::Identity(4, 4);
    Eigen::VectorXd f = Eigen::VectorXd::Zero(4);

    CHECK_THROWS_KIND(fall_n::math::condense(K, f, 0), fall_n::ErrorKind::usage);
}

TEST_CASE("no internal DOFs left throws")
{
    Eigen::MatrixXd K = Eigen::MatrixXd::Identity(4, 4);
    Eigen::VectorXd f = Eigen::VectorXd::Zero(4);

    CHECK_THROWS_KIND(fall_n::math::condense(K, f, 4), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(fall_n::math::condense(K, f, 5), fall_n::ErrorKind::usage);
}

TEST_CASE("singular internal block throws")
{
    // K_ii is the zero bottom-right 2x2 block.
    Eigen::MatrixXd K(4, 4);
    // clang-format off: one matrix row per line
    K << 5, 1, 0, 0,
         1, 5, 0, 0,
         0, 0, 0, 0,
         0, 0, 0, 0;
    // clang-format on

    Eigen::VectorXd f = Eigen::VectorXd::Ones(4);

    CHECK_THROWS_KIND(fall_n::math::condense(K, f, 2), fall_n::ErrorKind::input);
}

TEST_CASE("recovery with a wrong external size throws")
{
    Eigen::MatrixXd K(3, 3);
    // clang-format off: one matrix row per line
    K << 4, 1, 2,
         1, 3, 1,
         2, 1, 5;
    // clang-format on

    Eigen::VectorXd f(3);
    f << 1, 2, 3;

    auto cs = fall_n::math::condense(K, f, 2);

    Eigen::VectorXd u_wrong(5);
    u_wrong.setZero();

    CHECK_THROWS_KIND(fall_n::math::recover(cs, u_wrong), fall_n::ErrorKind::usage);
}

// One external and one internal DOF:
// K = [a  b; b  c], f = [f_e; f_i]  →  K̂ = a - b²/c,  f̂ = f_e - b·f_i/c
TEST_CASE("2x2 system condenses to a scalar")
{
    const double a = 10.0, b = 3.0, c = 5.0;
    const double fe = 7.0, fi = 2.0;

    Eigen::MatrixXd K(2, 2);
    // clang-format off: one matrix row per line
    K << a, b,
         b, c;
    // clang-format on

    Eigen::VectorXd f(2);
    f << fe, fi;

    auto cs = fall_n::math::condense(K, f, 1);

    const double K_hat_expected = a - b * b / c;   // 10 - 9/5 = 8.2
    const double f_hat_expected = fe - b * fi / c; // 7 - 6/5 = 5.8

    CHECK_WITHIN(cs.K_hat(0, 0), K_hat_expected, 1e-12);
    CHECK_WITHIN(cs.f_hat(0), f_hat_expected, 1e-12);

    double u_e = cs.f_hat(0) / cs.K_hat(0, 0);
    Eigen::VectorXd u_ext(1);
    u_ext << u_e;

    Eigen::VectorXd u_int = fall_n::math::recover(cs, u_ext);

    Eigen::VectorXd u_full = K.ldlt().solve(f);
    CHECK_WITHIN(u_ext(0), u_full(0), 1e-12);
    CHECK_WITHIN(u_int(0), u_full(1), 1e-12);
}

TEST_CASE("sparse Schur operator matches the dense contraction")
{
    Eigen::MatrixXd K_ff(3, 3);
    // clang-format off: one matrix row per line
    K_ff << 6.0, -1.0, 0.5,
            -1.0, 5.0, -1.5,
             0.5, -1.5, 4.5;

    Eigen::MatrixXd K_cf(2, 3);
    K_cf << 0.8, -0.4, 0.2,
           -0.1,  0.6, 0.5;

    Eigen::MatrixXd K_fc = K_cf.transpose();

    Eigen::MatrixXd T(2, 2);
    T << 1.0, 0.0,
         0.25, 1.0;

    Eigen::MatrixXd K_cc(2, 2);
    K_cc << 7.0, 1.2,
            1.2, 6.0;
    // clang-format on

    const Eigen::MatrixXd expected = K_cc * T - K_cf * K_ff.ldlt().solve(K_fc * T);

    auto sparse_result = fall_n::math::apply_condensed_operator(to_sparse(K_ff), to_sparse(K_cf),
                                                                K_fc * T, K_cc * T);

    CHECK(sparse_result.status == fall_n::math::SchurStatus::success);
    CHECK_ENTRIES_WITHIN(sparse_result.S_T, expected, 1e-12);
    CHECK_WITHIN(sparse_result.solve_residual, 0.0, 1e-12);
}

TEST_CASE("sparse Schur workspace reuses the symbolic factorization")
{
    Eigen::MatrixXd K_ff_1(3, 3);
    // clang-format off: one matrix row per line
    K_ff_1 << 5.0, -1.0,  0.0,
             -1.0, 4.5, -0.8,
              0.0, -0.8, 3.8;
    // clang-format on

    Eigen::MatrixXd K_ff_2 = K_ff_1;
    K_ff_2(0, 0) += 0.4;
    K_ff_2(1, 1) += 0.2;
    K_ff_2(2, 2) += 0.1;

    Eigen::MatrixXd K_cf(2, 3);
    // clang-format off: one matrix row per line
    K_cf << 0.7, 0.0, -0.3,
            0.2, 0.4,  0.1;

    Eigen::MatrixXd K_fc_times_T(3, 2);
    K_fc_times_T << 0.7,  0.2,
                    0.0,  0.4,
                   -0.25, 0.05;

    Eigen::MatrixXd K_cc_times_T(2, 2);
    K_cc_times_T << 3.5, 0.2,
                    0.2, 2.8;
    // clang-format on

    fall_n::math::SchurWorkspace<Eigen::SparseMatrix<double>> workspace;

    const auto first = fall_n::math::apply_condensed_operator(
        to_sparse(K_ff_1), to_sparse(K_cf), K_fc_times_T, K_cc_times_T, 1.0e-8, &workspace);
    const auto second = fall_n::math::apply_condensed_operator(
        to_sparse(K_ff_2), to_sparse(K_cf), K_fc_times_T, K_cc_times_T, 1.0e-8, &workspace);

    CHECK(first.status == fall_n::math::SchurStatus::success);
    CHECK(second.status == fall_n::math::SchurStatus::success);
    CHECK_FALSE(first.pattern_reused);
    CHECK(second.pattern_reused);
    CHECK(first.num_symbolic == 1);
    CHECK(second.num_symbolic == 1);
    CHECK_WITHIN(second.solve_residual, 0.0, 1e-12);
}
