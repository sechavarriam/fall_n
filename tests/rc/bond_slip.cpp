// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the penalty coupling law (linear default, plain and adaptive bond-slip regularizations)
// and the serendipity basis of the bar-to-host ties.

#include <array>
#include <cmath>
#include <vector>

#include "doctest.h"

#include <fall_n/rc/BondSlip.hh>

namespace {

bool within_tol(double a, double b, double tol)
{
    return std::abs(a - b) <= tol;
}

} // namespace

TEST_CASE("default penalty law is linear")
{
    fall_n::rc::BondSlip law;
    const double alpha = 280000.0;
    const double gap = 1.2e-4;
    const auto response = law.evaluate(gap, alpha);

    CHECK(within_tol(response.force, alpha * gap, 1.0e-12));
    CHECK(within_tol(response.tangent, alpha, 1.0e-12));
}

TEST_CASE("bond-slip regularization softens an odd force law")
{
    fall_n::rc::BondSlip law;
    law.saturating = true;
    law.slip_scale = 5.0e-4;
    law.residual_ratio = 0.2;

    const double alpha = 280000.0;
    const double small_gap = 1.0e-8;
    const double large_gap = 4.0e-3;

    const auto origin = law.evaluate(0.0, alpha);
    const auto positive = law.evaluate(large_gap, alpha);
    const auto negative = law.evaluate(-large_gap, alpha);
    const auto small_response = law.evaluate(small_gap, alpha);

    // Zero force at zero slip, initial tangent equal to the penalty.
    CHECK(within_tol(origin.force, 0.0, 1.0e-14));
    CHECK(within_tol(origin.tangent, alpha, 1.0e-9));
    // Tangent softens but stays positive; force is odd in the gap.
    CHECK(positive.tangent < alpha);
    CHECK(positive.tangent > 0.0);
    CHECK(within_tol(positive.force, -negative.force, 1.0e-9));
    // Small-slip secant stays close to the initial penalty.
    CHECK(std::abs(small_response.force / small_gap - alpha) < 5.0);

    const double h = 1.0e-7;
    const auto plus = law.evaluate(large_gap + h, alpha);
    const auto minus = law.evaluate(large_gap - h, alpha);
    const double fd_tangent = (plus.force - minus.force) / (2.0 * h);

    // Analytic tangent matches a central finite difference.
    CHECK(std::abs(fd_tangent - positive.tangent) < 1.0e-1);
}

TEST_CASE("adaptive bond-slip regularization grows the reference and degrades the residual")
{
    fall_n::rc::BondSlip law;
    law.saturating = true;
    law.slip_scale = 5.0e-4;
    law.residual_ratio = 0.2;
    law.adaptive = true;
    law.max_slip_factor = 4.0;
    law.min_residual_ratio = 0.05;

    const double alpha = 280000.0;
    const double small_gap = 1.0e-8;
    const double large_gap = 4.0e-3;

    const auto small_state = law.scales(small_gap);
    const auto large_state = law.scales(large_gap);
    const auto large = law.evaluate(large_gap, alpha);

    // Initial reference kept at tiny slip, enlarged at large slip.
    CHECK(within_tol(small_state.slip_scale, law.slip_scale, 1.0e-8));
    CHECK(large_state.slip_scale > law.slip_scale);
    CHECK(large_state.residual_ratio < law.residual_ratio);
    CHECK(large.tangent > 0.0);
    CHECK(large.tangent < alpha);

    const double h = 1.0e-7;
    const auto plus = law.evaluate(large_gap + h, alpha);
    const auto minus = law.evaluate(large_gap - h, alpha);
    const double fd_tangent = (plus.force - minus.force) / (2.0 * h);

    CHECK(std::abs(fd_tangent - large.tangent) < 1.0e-1);
}

TEST_CASE("the 20-node shape functions of the ties interpolate the nodes and sum to one")
{
    // serendipity nodes: grid offsets with at most one offset equal to 1
    std::vector<std::array<int, 3>> nodes;
    for (int i2 = 0; i2 < 3; ++i2) {
        for (int i1 = 0; i1 < 3; ++i1) {
            for (int i0 = 0; i0 < 3; ++i0) {
                if ((i0 == 1) + (i1 == 1) + (i2 == 1) <= 1) {
                    nodes.push_back({i0, i1, i2});
                }
            }
        }
    }
    REQUIRE(nodes.size() == 20);

    // N_a at node b is the Kronecker delta
    for (const auto& a : nodes) {
        for (const auto& b : nodes) {
            const std::array<double, 3> at{b[0] - 1.0, b[1] - 1.0, b[2] - 1.0};
            CHECK(fall_n::rc::detail::hex20_shape(a, at) == (a == b ? 1.0 : 0.0));
        }
    }

    // the functions sum to one inside the cell
    const std::array<double, 3> point{0.3, -0.7, 0.45};
    double sum = 0.0;
    for (const auto& a : nodes) {
        sum += fall_n::rc::detail::hex20_shape(a, point);
    }
    CHECK(within_tol(sum, 1.0, 1.0e-14));
}
