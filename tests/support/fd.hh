// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Central finite differences for checking tangents in tests.
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace fall_n::test {

/// Jacobian of f at x by central differences, column by column.
/// The step for column j is h * max(1, |x_j|), so it scales with the variable.
/// `f` maps an Eigen::VectorXd to an Eigen::VectorXd of fixed size.
template <class F>
Eigen::MatrixXd fd_jacobian(F&& f, const Eigen::VectorXd& x, double h = 1e-6)
{
    const Eigen::VectorXd f0 = f(x);
    Eigen::MatrixXd J(f0.size(), x.size());
    Eigen::VectorXd xp = x;
    Eigen::VectorXd xm = x;
    for (Eigen::Index j = 0; j < x.size(); ++j) {
        const double step = h * std::max(1.0, std::abs(x(j)));
        xp(j) = x(j) + step;
        xm(j) = x(j) - step;
        J.col(j) = (f(xp) - f(xm)) / (2.0 * step);
        xp(j) = x(j);
        xm(j) = x(j);
    }
    return J;
}

} // namespace fall_n::test
