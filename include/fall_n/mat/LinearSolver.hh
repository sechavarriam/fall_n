// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The linear solve inside each Newton iteration of a local constitutive problem,
/// (∂r/∂x) Δx = −r(x): the concept LinearSolver that a policy for it models, and the default
/// policy mat::DirectSolver (scalar division, or full-pivot LU for a small dense system).

#include <concepts>
#include <type_traits>

namespace fall_n::mat {

/// A policy that returns the Newton correction Δx of a local problem.
///
/// solver.solve(jacobian, residual) returns Δx with (∂r/∂x) Δx = −r, of the unknown's type.
///
/// \tparam Solver     the policy
/// \tparam Unknown   type of the unknown x and of Δx: double or a fixed-size Eigen vector
/// \tparam Jacobian  type of ∂r/∂x: double or a square Eigen matrix
/// \tparam Residual  type of r: double or an Eigen vector
template <typename Solver, typename Unknown, typename Jacobian, typename Residual>
concept LinearSolver =
    requires(const Solver& solver, const Jacobian& jacobian, const Residual& residual) {
        { solver.solve(jacobian, residual) } -> std::same_as<Unknown>;
    };

/// Direct solve of the local Newton system, the default LinearSolver of Newton.
struct DirectSolver {
    /// Newton correction Δx = −(∂r/∂x)⁻¹ r.
    ///
    /// For an arithmetic residual it returns −r / (∂r/∂x); a zero derivative gives an infinite
    /// or NaN correction (not checked). For a vector residual it solves the dense system with
    /// Eigen's full-pivot LU and returns an evaluated vector; a singular Jacobian is not
    /// detected (not checked).
    ///
    /// \param jacobian  ∂r/∂x at the current iterate
    /// \param residual  r at the current iterate
    template <typename Jacobian, typename Residual>
    [[nodiscard]] auto solve(const Jacobian& jacobian, const Residual& residual) const
    {
        if constexpr (std::is_arithmetic_v<std::remove_cvref_t<Residual>>) {
            return -residual / jacobian;
        } else {
            return jacobian.fullPivLu().solve(-residual).eval();
        }
    }
};

} // namespace fall_n::mat
