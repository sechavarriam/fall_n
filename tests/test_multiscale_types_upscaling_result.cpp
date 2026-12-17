// Tests for UpscalingResult: well-formedness and the guarded smoke gate.

#include "doctest.h"

#include "src/analysis/MultiscaleTypes.hh"

namespace {

using fall_n::fe2::UpscalingResult;
using fall_n::fe2::ResponseStatus;
using fall_n::fe2::TangentLinearizationScheme;
using fall_n::fe2::CondensedTangentStatus;

// Well-formed elastic stub: 6x6 (axial+bending+shear+torsion package).
fall_n::fe2::UpscalingResult make_ok() {
    fall_n::fe2::UpscalingResult ok{};
    ok.eps_ref = Eigen::VectorXd::Zero(6);
    ok.f_hom   = Eigen::VectorXd::Zero(6);
    ok.D_hom   = Eigen::MatrixXd::Identity(6, 6);
    ok.converged = true;
    ok.snes_iters = 3;
    ok.frobenius_residual = 1.0e-6;
    ok.status = fall_n::fe2::ResponseStatus::Ok;
    ok.tangent_scheme = fall_n::fe2::TangentLinearizationScheme::LinearizedCondensation;
    ok.condensed_status = fall_n::fe2::CondensedTangentStatus::Success;
    return ok;
}

}  // namespace

TEST_CASE("default-constructed result is not well formed and fails the gate") {
    fall_n::fe2::UpscalingResult empty{};
    CHECK(!empty.is_well_formed());
    CHECK(!empty.passes_guarded_smoke_gate());
}

TEST_CASE("well-formed elastic result passes the gate within its budget") {
    const fall_n::fe2::UpscalingResult ok = make_ok();
    CHECK(ok.is_well_formed());
    CHECK(ok.passes_guarded_smoke_gate());           // default gate
    CHECK(ok.passes_guarded_smoke_gate(0.03, 6));     // explicit gate
    CHECK(!ok.passes_guarded_smoke_gate(0.03, 2));    // tighter SNES budget
}

TEST_CASE("gate rejects failed or inconsistent results") {
    const fall_n::fe2::UpscalingResult ok = make_ok();

    SUBCASE("not converged, even with a low residual") {
        fall_n::fe2::UpscalingResult diverged = ok;
        diverged.converged = false;
        CHECK(!diverged.passes_guarded_smoke_gate());
    }
    SUBCASE("solve failed status") {
        fall_n::fe2::UpscalingResult failed = ok;
        failed.status = fall_n::fe2::ResponseStatus::SolveFailed;
        CHECK(!failed.passes_guarded_smoke_gate());
    }
    SUBCASE("Frobenius residual above the threshold") {
        fall_n::fe2::UpscalingResult drifty = ok;
        drifty.frobenius_residual = 0.05;
        CHECK(!drifty.passes_guarded_smoke_gate(0.03, 6));
    }
    SUBCASE("mismatched tangent dimensions") {
        fall_n::fe2::UpscalingResult mismatch = ok;
        mismatch.D_hom = Eigen::MatrixXd::Identity(5, 6);
        CHECK(!mismatch.is_well_formed());
        CHECK(!mismatch.passes_guarded_smoke_gate());
    }
}
