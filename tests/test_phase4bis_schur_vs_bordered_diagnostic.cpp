// Compares Schur condensation with bordered mixed control on an elastic sub-model.
//
// For an elastic local sub-model with stiffness K partitioned into
// boundary (B) and interior (I) DOFs:
//
//     [ K_BB  K_BI ] [ u_B ]   [ f_B ]
//     [ K_IB  K_II ] [ u_I ] = [ 0   ]
//
// the homogenised tangent obtained by Schur condensation is
//
//     D_hom_schur = K_BB - K_BI * K_II^-1 * K_IB
//
// The bordered mixed-control route imposes u_B as control and solves for
// the resulting f_B; for an elastic problem (linear, no active set) its
// tangent must agree with D_hom_schur to numerical precision.
//
// The synthetic K is a positive-definite shifted Gram matrix with 6 boundary
// and 12 interior DOFs, which keeps the test deterministic and dependency-free.

#include <cmath>
#include <cstdlib>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/analysis/MultiscaleTypes.hh"

using fall_n::fe2::CondensedTangentStatus;
using fall_n::fe2::ResponseStatus;
using fall_n::fe2::TangentLinearizationScheme;
using fall_n::fe2::UpscalingResult;

namespace {

Eigen::MatrixXd make_spd(int n, double diag_shift, unsigned seed) {
    std::srand(seed);
    Eigen::MatrixXd A = Eigen::MatrixXd::Random(n, n);
    Eigen::MatrixXd K = A.transpose() * A;
    K += diag_shift * Eigen::MatrixXd::Identity(n, n);
    return K;
}

fall_n::fe2::UpscalingResult schur_condense(const Eigen::MatrixXd& K_BB,
                               const Eigen::MatrixXd& K_BI,
                               const Eigen::MatrixXd& K_IB,
                               const Eigen::MatrixXd& K_II) {
    fall_n::fe2::UpscalingResult r{};
    Eigen::LLT<Eigen::MatrixXd> chol(K_II);
    if (chol.info() != Eigen::Success) {
        r.status = fall_n::fe2::ResponseStatus::SolveFailed;
        r.condensed_status = fall_n::fe2::CondensedTangentStatus::FactorizationFailed;
        return r;
    }
    r.D_hom = K_BB - K_BI * chol.solve(K_IB);
    r.f_hom = Eigen::VectorXd::Zero(K_BB.rows());
    r.eps_ref = Eigen::VectorXd::Zero(K_BB.rows());
    r.converged = true;
    r.snes_iters = 1;
    r.frobenius_residual = 0.0;
    r.status = fall_n::fe2::ResponseStatus::Ok;
    r.tangent_scheme = fall_n::fe2::TangentLinearizationScheme::LinearizedCondensation;
    r.condensed_status = fall_n::fe2::CondensedTangentStatus::Success;
    return r;
}

fall_n::fe2::UpscalingResult bordered_solve(const Eigen::MatrixXd& K_BB,
                               const Eigen::MatrixXd& K_BI,
                               const Eigen::MatrixXd& K_IB,
                               const Eigen::MatrixXd& K_II) {
    // For an elastic problem the bordered mixed-control tangent is
    // recovered column-by-column from probe displacements u_B = e_k.
    fall_n::fe2::UpscalingResult r{};
    const Eigen::Index nB = K_BB.rows();
    Eigen::MatrixXd D(nB, nB);
    Eigen::LLT<Eigen::MatrixXd> chol(K_II);
    if (chol.info() != Eigen::Success) {
        r.status = fall_n::fe2::ResponseStatus::SolveFailed;
        return r;
    }
    for (Eigen::Index k = 0; k < nB; ++k) {
        Eigen::VectorXd uB = Eigen::VectorXd::Zero(nB);
        uB(k) = 1.0;
        Eigen::VectorXd uI = -chol.solve(K_IB * uB);
        Eigen::VectorXd fB = K_BB * uB + K_BI * uI;
        D.col(k) = fB;
    }
    r.D_hom = D;
    r.f_hom = Eigen::VectorXd::Zero(nB);
    r.eps_ref = Eigen::VectorXd::Zero(nB);
    r.converged = true;
    r.snes_iters = static_cast<std::size_t>(nB);
    r.frobenius_residual = 0.0;
    r.status = fall_n::fe2::ResponseStatus::Ok;
    r.tangent_scheme = fall_n::fe2::TangentLinearizationScheme::LinearizedCondensation;
    r.condensed_status = fall_n::fe2::CondensedTangentStatus::Success;
    return r;
}

}  // namespace

TEST_CASE("Schur condensation and bordered mixed control give the same elastic tangent") {
    constexpr int nB = 6;
    constexpr int nI = 12;
    const Eigen::MatrixXd K = make_spd(nB + nI, 1.0e-1, 42u);

    const Eigen::MatrixXd K_BB = K.topLeftCorner(nB, nB);
    const Eigen::MatrixXd K_BI = K.topRightCorner(nB, nI);
    const Eigen::MatrixXd K_IB = K.bottomLeftCorner(nI, nB);
    const Eigen::MatrixXd K_II = K.bottomRightCorner(nI, nI);

    fall_n::fe2::UpscalingResult r_schur    = schur_condense(K_BB, K_BI, K_IB, K_II);
    fall_n::fe2::UpscalingResult r_bordered = bordered_solve(K_BB, K_BI, K_IB, K_II);

    // Both results are well formed and pass the guarded smoke gate at 0.005.
    REQUIRE(r_schur.is_well_formed());
    REQUIRE(r_bordered.is_well_formed());
    CHECK(r_schur.passes_guarded_smoke_gate(0.005, 1));
    CHECK(r_bordered.passes_guarded_smoke_gate(0.005, nB));

    const double frob_gap =
        (r_bordered.D_hom - r_schur.D_hom).norm() / r_schur.D_hom.norm();
    const double max_abs_gap =
        (r_bordered.D_hom - r_schur.D_hom).cwiseAbs().maxCoeff();

    CHECK(frob_gap < 1.0e-9);
    CHECK(max_abs_gap < 1.0e-9);

    // The elastic problem gives a symmetric D_hom.
    const double sym_gap =
        (r_schur.D_hom - r_schur.D_hom.transpose()).norm() /
        r_schur.D_hom.norm();
    CHECK(sym_gap < 1.0e-9);
}
