// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for HomogenizedResponse: well-formedness and the guarded smoke gate.

#include "doctest.h"

#include <fall_n/fe2/SectionResponse.hh>

namespace {

using fall_n::fe2::HomogenizedResponse;
using fall_n::fe2::ResponseStatus;
using fall_n::fe2::TangentScheme;
using fall_n::fe2::CondensationStatus;

// Well-formed elastic stub: 6x6 (axial+bending+shear+torsion package).
fall_n::fe2::HomogenizedResponse make_ok()
{
    fall_n::fe2::HomogenizedResponse ok{};
    ok.strain_ref = Eigen::VectorXd::Zero(6);
    ok.resultants = Eigen::VectorXd::Zero(6);
    ok.tangent = Eigen::MatrixXd::Identity(6, 6);
    ok.converged = true;
    ok.num_iter = 3;
    ok.residual_norm = 1.0e-6;
    ok.status = fall_n::fe2::ResponseStatus::ok;
    ok.scheme = fall_n::fe2::TangentScheme::condensed;
    ok.condensation = fall_n::fe2::CondensationStatus::success;
    return ok;
}

} // namespace

TEST_CASE("default-constructed result is not well formed and fails the gate")
{
    fall_n::fe2::HomogenizedResponse empty{};
    CHECK(!empty.is_valid());
    CHECK(!empty.is_acceptable());
}

TEST_CASE("well-formed elastic result passes the gate within its budget")
{
    const fall_n::fe2::HomogenizedResponse ok = make_ok();
    CHECK(ok.is_valid());
    CHECK(ok.is_acceptable());         // default gate
    CHECK(ok.is_acceptable(0.03, 6));  // explicit gate
    CHECK(!ok.is_acceptable(0.03, 2)); // tighter SNES budget
}

TEST_CASE("gate rejects failed or inconsistent results")
{
    const fall_n::fe2::HomogenizedResponse ok = make_ok();

    SUBCASE("not converged, even with a low residual")
    {
        fall_n::fe2::HomogenizedResponse diverged = ok;
        diverged.converged = false;
        CHECK(!diverged.is_acceptable());
    }
    SUBCASE("solve failed status")
    {
        fall_n::fe2::HomogenizedResponse failed = ok;
        failed.status = fall_n::fe2::ResponseStatus::solve_failed;
        CHECK(!failed.is_acceptable());
    }
    SUBCASE("Frobenius residual above the threshold")
    {
        fall_n::fe2::HomogenizedResponse drifty = ok;
        drifty.residual_norm = 0.05;
        CHECK(!drifty.is_acceptable(0.03, 6));
    }
    SUBCASE("mismatched tangent dimensions")
    {
        fall_n::fe2::HomogenizedResponse mismatch = ok;
        mismatch.tangent = Eigen::MatrixXd::Identity(5, 6);
        CHECK(!mismatch.is_valid());
        CHECK(!mismatch.is_acceptable());
    }
}
