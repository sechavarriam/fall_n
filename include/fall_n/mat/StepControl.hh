// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Step control of the local Newton solver, which decides how much of the Newton correction
/// Δx is applied: the concept StepControl, mat::FullStep (the whole correction) and
/// mat::Backtracking (step halving until the residual norm passes the Armijo test).

#include <concepts>

#include <fall_n/mat/PointProblem.hh>

namespace fall_n::mat {

/// A policy that turns a Newton correction Δx into the step the solver applies.
///
/// policy.compute(problem, relation, context, x, Δx, ‖r(x)‖) returns the step, of the
/// problem's unknown_type. The solver adds it to x and then projects x through the problem. A
/// zero step says that the policy found no acceptable one, and the solver stops at x.
///
/// \tparam Policy    the step-control policy
/// \tparam Problem   the local problem (PointProblem)
/// \tparam Relation  the constitutive relation passed to the problem
/// \tparam Context  the context of the solve
template <typename Policy, typename Problem, typename Relation, typename Context>
concept StepControl = requires(const Policy& policy,
                               const Problem& problem,
                               const Relation& relation,
                               const Context& context,
                               const typename Problem::unknown_type& unknown,
                               const typename Problem::unknown_type& delta_unknown,
                               double residual_norm) {
    {
        policy.compute(problem, relation, context, unknown, delta_unknown, residual_norm)
    } -> std::same_as<typename Problem::unknown_type>;
};

/// Full Newton step: the correction Δx unchanged, the default StepControl of Newton.
struct FullStep {
    /// Returns delta_unknown; the other arguments are not read.
    template <typename Problem, typename Relation, typename Context>
    [[nodiscard]] auto compute(const Problem&,
                               const Relation&,
                               const Context&,
                               const typename Problem::unknown_type&,
                               const typename Problem::unknown_type& delta_unknown,
                               double) const -> typename Problem::unknown_type
    {
        return delta_unknown;
    }
};

/// Backtracking line search with the Armijo sufficient-decrease test [Armijo1966_Minimization].
///
/// The merit function is the norm the solver drives to zero, m(s) = ‖r(x + s·Δx)‖. Along the
/// Newton correction r(x + s·Δx) = (1 − s) r(x) + O(s²), so m′(0) = −‖r(x)‖ in any norm, and
/// the test on the longest of the steps s ∈ {1, c, c², …} is
///     ‖r(x + s·Δx)‖ ≤ (1 − c₁ s) ‖r(x)‖,
/// a monotonicity test of damped Newton methods [Deuflhard2011_NewtonMethods]. Near a regular
/// root the full step passes, so the quadratic convergence stays. When no candidate passes, the
/// policy returns a zero step, and Newton stops at x and reports it as not converged.
///
/// \tparam MaxBacktracks  number of candidate steps, > 0 (checked at compile time)
template <int MaxBacktracks = 8>
struct Backtracking {
    static_assert(MaxBacktracks > 0, "Backtracking needs MaxBacktracks > 0");

    /// Contraction factor c of the step, 0 < c < 1 (not checked) [-].
    double contraction{0.5};
    /// Sufficient-decrease constant c₁, 0 < c₁ < 1 (not checked) [-].
    ///
    /// The default 1e-4 is the usual value, small enough to accept nearly every decrease and
    /// large enough to reject steps that barely make one [NocedalWright2006_NumericalOptimization].
    double sufficient_decrease{1.0e-4};

    /// Step s·Δx for the first s = cᵏ, k = 0, …, MaxBacktracks − 1, whose projected candidate
    /// x + s·Δx passes the test; zero when none does.
    ///
    /// The returned step is not projected; the solver projects after adding it, which gives the
    /// candidate that was tested.
    ///
    /// \param problem                local problem, evaluated at each candidate
    /// \param relation               relation passed to the problem
    /// \param context                context of the solve
    /// \param unknown                current iterate x
    /// \param delta_unknown          Newton correction Δx
    /// \param current_residual_norm  ‖r(x)‖ in the problem's residual_norm
    template <typename Problem, typename Relation, typename Context>
        requires PointProblem<Problem, Relation, Context>
    [[nodiscard]] auto compute(const Problem& problem,
                               const Relation& relation,
                               const Context& context,
                               const typename Problem::unknown_type& unknown,
                               const typename Problem::unknown_type& delta_unknown,
                               double current_residual_norm) const -> typename Problem::unknown_type
    {
        double scale = 1.0;
        for (int i = 0; i < MaxBacktracks; ++i) {
            typename Problem::unknown_type x_trial = unknown + scale * delta_unknown;
            x_trial = detail::project(problem, x_trial);
            const auto r_trial = problem.residual(relation, context, x_trial);
            const double candidate_norm = problem.residual_norm(r_trial);
            if (candidate_norm <= (1.0 - sufficient_decrease * scale) * current_residual_norm) {
                return scale * delta_unknown;
            }
            scale *= contraction;
        }
        // Zero by value: 0·Δx is NaN for the infinite correction of a singular Jacobian.
        if constexpr (detail::Scalar<typename Problem::unknown_type>) {
            return 0.0;
        } else {
            return Problem::unknown_type::Zero();
        }
    }
};

} // namespace fall_n::mat
