// Tests the penalty coupling law: linear default and the plain and adaptive bond-slip regularizations.

#include <cmath>

#include "doctest.h"

#include "src/analysis/PenaltyCoupling.hh"

namespace {

bool near(double a, double b, double tol)
{
    return std::abs(a - b) <= tol;
}

}  // namespace

TEST_CASE("default penalty law is linear")
{
    fall_n::rc::PenaltyCouplingLaw law;
    const double alpha = 280000.0;
    const double gap = 1.2e-4;
    const auto response = law.evaluate(gap, alpha);

    CHECK(near(response.force, alpha * gap, 1.0e-12));
    CHECK(near(response.tangent, alpha, 1.0e-12));
}

TEST_CASE("bond-slip regularization softens an odd force law")
{
    fall_n::rc::PenaltyCouplingLaw law;
    law.bond_slip_regularization = true;
    law.slip_reference_m = 5.0e-4;
    law.residual_stiffness_ratio = 0.2;

    const double alpha = 280000.0;
    const double small_gap = 1.0e-8;
    const double large_gap = 4.0e-3;

    const auto origin = law.evaluate(0.0, alpha);
    const auto positive = law.evaluate(large_gap, alpha);
    const auto negative = law.evaluate(-large_gap, alpha);
    const auto small = law.evaluate(small_gap, alpha);

    // Zero force at zero slip, initial tangent equal to the penalty.
    CHECK(near(origin.force, 0.0, 1.0e-14));
    CHECK(near(origin.tangent, alpha, 1.0e-9));
    // Tangent softens but stays positive; force is odd in the gap.
    CHECK(positive.tangent < alpha);
    CHECK(positive.tangent > 0.0);
    CHECK(near(positive.force, -negative.force, 1.0e-9));
    // Small-slip secant stays close to the initial penalty.
    CHECK(std::abs(small.force / small_gap - alpha) < 5.0);

    const double h = 1.0e-7;
    const auto plus = law.evaluate(large_gap + h, alpha);
    const auto minus = law.evaluate(large_gap - h, alpha);
    const double fd_tangent = (plus.force - minus.force) / (2.0 * h);

    // Analytic tangent matches a central finite difference.
    CHECK(std::abs(fd_tangent - positive.tangent) < 1.0e-1);
}

TEST_CASE("adaptive bond-slip regularization grows the reference and degrades the residual")
{
    fall_n::rc::PenaltyCouplingLaw law;
    law.bond_slip_regularization = true;
    law.slip_reference_m = 5.0e-4;
    law.residual_stiffness_ratio = 0.2;
    law.adaptive_slip_regularization = true;
    law.adaptive_slip_reference_max_factor = 4.0;
    law.adaptive_residual_stiffness_ratio_floor = 0.05;

    const double alpha = 280000.0;
    const double small_gap = 1.0e-8;
    const double large_gap = 4.0e-3;

    const auto small_state = law.effective_state(small_gap);
    const auto large_state = law.effective_state(large_gap);
    const auto large = law.evaluate(large_gap, alpha);

    // Initial reference kept at tiny slip, enlarged at large slip.
    CHECK(near(small_state.slip_reference_m, law.slip_reference_m, 1.0e-8));
    CHECK(large_state.slip_reference_m > law.slip_reference_m);
    CHECK(large_state.residual_stiffness_ratio <
          law.residual_stiffness_ratio);
    CHECK(large.tangent > 0.0);
    CHECK(large.tangent < alpha);

    const double h = 1.0e-7;
    const auto plus = law.evaluate(large_gap + h, alpha);
    const auto minus = law.evaluate(large_gap - h, alpha);
    const double fd_tangent = (plus.force - minus.force) / (2.0 * h);

    CHECK(std::abs(fd_tangent - large.tangent) < 1.0e-1);
}
