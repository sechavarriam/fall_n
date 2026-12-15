#ifndef FALL_N_LOCAL_STEP_CONTROL_HH
#define FALL_N_LOCAL_STEP_CONTROL_HH

/// \file
/// Step control of the local Newton solver, which decides how much of the Newton correction
/// Δx is applied: the concept StepControl, mat::FullStep (the whole correction) and
/// mat::Backtracking (step halving until the residual norm decreases).

#include <concepts>

#include "LocalNonlinearProblem.hh"

namespace fall_n::mat {

/// A policy that turns a Newton correction Δx into the step the solver applies.
///
/// policy.compute(problem, relation, context, x, Δx, ‖r(x)‖) returns the step, of the
/// problem's unknown_type. The solver adds it to x and then projects x through the problem.
///
/// \tparam Policy    the step-control policy
/// \tparam Problem   the local problem (PointProblem)
/// \tparam Relation  the constitutive relation passed to the problem
/// \tparam ContextT  the context of the solve
template <typename Policy, typename Problem, typename Relation, typename ContextT>
concept StepControl = requires(
    const Policy& policy,
    const Problem& problem,
    const Relation& relation,
    const ContextT& context,
    const typename Problem::unknown_type& unknown,
    const typename Problem::unknown_type& delta_unknown,
    double residual_norm)
{
    { policy.compute(problem, relation, context, unknown, delta_unknown, residual_norm) }
        -> std::same_as<typename Problem::unknown_type>;
};

/// Full Newton step: the correction Δx unchanged, the default StepControl of Newton.
struct FullStep {
    /// Returns delta_unknown; the other arguments are not read.
    template <typename Problem, typename Relation, typename ContextT>
    [[nodiscard]] auto compute(
        const Problem&,
        const Relation&,
        const ContextT&,
        const typename Problem::unknown_type&,
        const typename Problem::unknown_type& delta_unknown,
        double) const
        -> typename Problem::unknown_type
    {
        return delta_unknown;
    }
};

/// Backtracking on the residual norm: the longest step s·Δx, s ∈ {1, c, c², …}, that lowers it.
///
/// Deviation from the Armijo rule [Armijo1966_Minimization]: a candidate is accepted on any
/// strict decrease of the residual norm, without a sufficient-decrease term, and when none of
/// the MaxBacktracks candidates decreases it the policy returns c^MaxBacktracks·Δx, a step
/// that was not tested, instead of rejecting the iteration.
///
/// \tparam MaxBacktracks  number of candidate steps, > 0 (checked at compile time)
template <int MaxBacktracks = 8>
struct Backtracking {
    static_assert(MaxBacktracks > 0);

    /// Contraction factor c of the step, 0 < c < 1 (not checked) [-].
    double contraction{0.5};

    /// Step s·Δx for the first s = cᵏ, k = 0, …, MaxBacktracks − 1, whose projected candidate
    /// x + s·Δx has residual norm below current_residual_norm; c^MaxBacktracks·Δx otherwise.
    ///
    /// The returned step is not projected; the solver projects after adding it.
    ///
    /// \param problem                local problem, evaluated at each candidate
    /// \param relation               relation passed to the problem
    /// \param context                context of the solve
    /// \param unknown                current iterate x
    /// \param delta_unknown          Newton correction Δx
    /// \param current_residual_norm  ‖r(x)‖ in the problem's residual_norm
    template <typename Problem, typename Relation, typename ContextT>
        requires PointProblem<Problem, Relation, ContextT>
    [[nodiscard]] auto compute(
        const Problem& problem,
        const Relation& relation,
        const ContextT& context,
        const typename Problem::unknown_type& unknown,
        const typename Problem::unknown_type& delta_unknown,
        double current_residual_norm) const
        -> typename Problem::unknown_type
    {
        double scale = 1.0;
        for (int i = 0; i < MaxBacktracks; ++i) {
            auto candidate_unknown = unknown + scale * delta_unknown;
            detail::project(problem, candidate_unknown);
            const auto candidate_residual =
                problem.residual(relation, context, candidate_unknown);
            const double candidate_norm =
                problem.residual_norm(candidate_residual);
            if (candidate_norm < current_residual_norm) {
                return scale * delta_unknown;
            }
            scale *= contraction;
        }
        return scale * delta_unknown;
    }
};

}  // namespace fall_n::mat

#endif // FALL_N_LOCAL_STEP_CONTROL_HH
