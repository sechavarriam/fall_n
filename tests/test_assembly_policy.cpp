// Tests for assembly::DirectAssembly and assembly::CondensedAssembly.

#include <cmath>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/elements/assembly/AssemblyPolicy.hh"

// ── Helpers ─────────────────────────────────────────────────────────────────

namespace {

// Passes when |a - b| <= tol.
void check_within(double a, double b, double tol) {
    INFO("|" << a << " - " << b << "| = " << std::abs(a - b) << ", tol = " << tol);
    CHECK(std::abs(a - b) <= tol);
}

// Passes when every entry satisfies |A(i,j) - B(i,j)| <= tol.
template <typename MA, typename MB>
void check_matrix_within(const MA& A, const MB& B, double tol) {
    REQUIRE(A.rows() == B.rows());
    REQUIRE(A.cols() == B.cols());
    Eigen::Index bad_i = -1, bad_j = -1;
    for (Eigen::Index i = 0; i < A.rows() && bad_i < 0; ++i)
        for (Eigen::Index j = 0; j < A.cols() && bad_i < 0; ++j)
            if (!(std::abs(A(i, j) - B(i, j)) <= tol)) { bad_i = i; bad_j = j; }
    INFO("first entry outside tol: (" << bad_i << "," << bad_j << ")");
    CHECK(bad_i < 0);
}

// Passes when every entry satisfies |a(i) - b(i)| <= tol.
template <typename VA, typename VB>
void check_vector_within(const VA& a, const VB& b, double tol) {
    REQUIRE(a.size() == b.size());
    Eigen::Index bad = -1;
    for (Eigen::Index i = 0; i < a.size() && bad < 0; ++i)
        if (!(std::abs(a(i) - b(i)) <= tol)) bad = i;
    INFO("first entry outside tol: [" << bad << "]");
    CHECK(bad < 0);
}

// A 4×4 SPD system with 2 external and 2 internal DOFs.
auto make_test_system() {
    Eigen::MatrixXd K(4, 4);
    K << 10,  2,  1,  0,
          2,  8,  0,  1,
          1,  0,  5,  1,
          0,  1,  1,  6;

    Eigen::VectorXd f(4);
    f << 5, 3, 1, 2;

    return std::make_pair(K, f);
}

} // namespace

// ============================================================================
//  DirectAssembly tests
// ============================================================================

TEST_CASE("direct assembly exposes internal dofs") {
    CHECK(assembly::DirectAssembly::exposes_internal_dofs);
}

TEST_CASE("direct assembly passes the system through") {
    auto [K, f] = make_test_system();
    assembly::DirectAssembly policy;

    auto ps = policy.prepare(K, f, 2);

    check_matrix_within(ps.K, K, 1e-15);
    check_vector_within(ps.f, f, 1e-15);
}

TEST_CASE("direct assembly recovers no internal dofs") {
    assembly::DirectAssembly policy;
    Eigen::VectorXd u_ext(2);
    u_ext << 1.0, 2.0;

    auto u_int = policy.recover_internal(u_ext);
    CHECK(u_int.size() == 0);
}

// ============================================================================
//  CondensedAssembly tests
// ============================================================================

TEST_CASE("condensed assembly hides internal dofs") {
    CHECK_FALSE(assembly::CondensedAssembly::exposes_internal_dofs);
}

TEST_CASE("condensed assembly produces the reduced system") {
    auto [K, f] = make_test_system();
    assembly::CondensedAssembly policy;

    auto ps = policy.prepare(K, f, 2);

    // K̂ is 2×2 (external DOFs only)
    CHECK(ps.K.rows() == 2);
    CHECK(ps.K.cols() == 2);
    CHECK(ps.f.size() == 2);
}

TEST_CASE("condensed assembly round trip matches the full solve") {
    auto [K, f] = make_test_system();
    assembly::CondensedAssembly policy;

    auto ps = policy.prepare(K, f, 2);

    // Solve reduced system
    Eigen::VectorXd u_ext = ps.K.ldlt().solve(ps.f);

    // Recover internal DOFs
    auto u_int = policy.recover_internal(u_ext);

    // Compare with the full direct solve
    Eigen::VectorXd u_full = K.ldlt().solve(f);

    constexpr double tol = 1e-12;
    check_vector_within(u_ext, u_full.head(2), tol);
    check_vector_within(u_int, u_full.tail(2), tol);

    // Residual of the assembled solution
    Eigen::VectorXd u_assembled(4);
    u_assembled << u_ext, u_int;
    double residual = (K * u_assembled - f).norm();
    check_within(residual, 0.0, tol);
}

TEST_CASE("condensed assembly clears its cache after recovery") {
    auto [K, f] = make_test_system();
    assembly::CondensedAssembly policy;

    policy.prepare(K, f, 2);
    CHECK(policy.has_cache());

    Eigen::VectorXd u_ext = Eigen::VectorXd::Zero(2);
    policy.recover_internal(u_ext);
    CHECK_FALSE(policy.has_cache());
}

TEST_CASE("condensed and direct solutions agree") {
    // 6×6 SPD, 4 ext + 2 int
    Eigen::MatrixXd A(6, 6);
    A << 3, 1, 0, 1, 0, 1,
         1, 4, 1, 0, 1, 0,
         0, 1, 5, 1, 0, 1,
         1, 0, 1, 6, 1, 0,
         0, 1, 0, 1, 7, 1,
         1, 0, 1, 0, 1, 8;
    Eigen::MatrixXd K = A.transpose() * A + 10.0 * Eigen::MatrixXd::Identity(6, 6);
    Eigen::VectorXd f(6);
    f << 1, 2, 3, 4, 5, 6;

    constexpr std::size_t n_ext = 4;

    // Direct: solve full system
    assembly::DirectAssembly direct;
    auto ps_d = direct.prepare(K, f, n_ext);
    Eigen::VectorXd u_direct = ps_d.K.ldlt().solve(ps_d.f);

    // Condensed: solve reduced, then recover
    assembly::CondensedAssembly condensed;
    auto ps_c = condensed.prepare(K, f, n_ext);
    Eigen::VectorXd u_ext = ps_c.K.ldlt().solve(ps_c.f);
    Eigen::VectorXd u_int = condensed.recover_internal(u_ext);

    Eigen::VectorXd u_condensed(6);
    u_condensed << u_ext, u_int;

    constexpr double tol = 1e-10;
    check_vector_within(u_condensed, u_direct, tol);
}

TEST_CASE("assembly policies satisfy the concept") {
    // The header also checks this with static_assert.
    CHECK((assembly::AssemblyPolicyLike<assembly::DirectAssembly>));
    CHECK((assembly::AssemblyPolicyLike<assembly::CondensedAssembly>));
}
