#pragma once

/// \file
/// Newton's method for a PointProblem at one material point: the concept ProblemSolver, the
/// result mat::PointReport, the acceptance test mat::local_solve_acceptable, the failure
/// report mat::throw_failure and the solver mat::Newton with its linear-solve and step-control
/// policies [Deuflhard2011_NewtonMethods].

#include <algorithm>
#include <concepts>
#include <limits>
#include <string_view>

#include <fall_n/mat/LinearSolver.hh>
#include <fall_n/mat/detail/newton_acceptance.hh>
#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/StepControl.hh>

namespace fall_n::mat {

/// A solver for local problems: solver.solve(problem, relation, context) returns a result
/// whose member solution has the problem's unknown_type.
///
/// \tparam Solver    the solver
/// \tparam Problem   the local problem, with unknown_type
/// \tparam Relation  the constitutive relation passed to the problem
/// \tparam ContextT  the context of the solve
template <typename Solver, typename Problem, typename Relation, typename ContextT>
concept ProblemSolver = requires(
    const Solver& solver,
    const Problem& problem,
    const Relation& relation,
    const ContextT& context)
{
    typename Problem::unknown_type;

    requires std::same_as<
        std::remove_cvref_t<decltype(solver.solve(problem, relation, context).solution)>,
        typename Problem::unknown_type>;
};

/// Result of a local Newton solve.
///
/// \tparam UnknownT  the problem's unknown_type
template <typename UnknownT>
struct PointReport {
    /// Returned iterate x, the root when converged.
    UnknownT solution{};
    /// True when residual_norm is below the solver's tolerance at solution.
    bool converged{false};
    /// Newton corrections applied before solution, at most the iteration cap.
    int num_iter{0};
    /// Problem::residual_norm at solution, in the residual's units.
    double residual_norm{0.0};
    /// Norm of the Newton correction at solution, an estimate of its distance to the root, in
    /// the unknown's units. Set only when the iteration ends without converging; +∞ otherwise.
    double newton_correction_norm{std::numeric_limits<double>::infinity()};
    /// Norm of solution, in the unknown's units. Set only when the iteration ends without
    /// converging; 0 otherwise.
    double solution_norm{0.0};
};

/// Result of a local solve with a flag converged, convertible to bool.
///
/// local_solve_acceptable uses a result without the flag as it is, and fe2::Analysis and
/// fe2::ConjugateLocal read the flag of the step result of a local model through it.
/// PointReport models it.
///
/// \tparam R  result type
template <typename R>
concept ConvergenceReport = requires(const R& r) {
    { r.converged } -> std::convertible_to<bool>;
};

/// Result of a local solve with the norm residual_norm of the residual at the returned iterate.
///
/// throw_failure reads it into its message. PointReport models it.
///
/// \tparam R  result type
template <typename R>
concept ResidualReport = requires(const R& r) { r.residual_norm; };

/// Result of a local solve with the three norms that is_stalled reads: residual_norm,
/// newton_correction_norm and solution_norm.
///
/// local_solve_acceptable accepts an unconverged result that carries them when the iteration
/// stalled at the precision of the unknown. PointReport models it.
///
/// \tparam R  result type
template <typename R>
concept StallReport = ResidualReport<R> && requires(const R& r) {
    r.newton_correction_norm;
    r.solution_norm;
};

/// Result of a local solve with its iteration count num_iter.
///
/// throw_failure reads it into its message. PointReport models it.
///
/// \tparam R  result type
template <typename R>
concept IterationReport = requires(const R& r) { r.num_iter; };

/// Whether the solution of a local solve may be used.
///
/// A result without a convergence flag is used as it is, and so is a converged one. A result
/// that did not converge is used only when it carries residual_norm,
/// newton_correction_norm and solution_norm and is_stalled accepts them, that is, when the
/// iteration stalled at the precision of the unknown.
///
/// \tparam ResultT  result of a solve, such as PointReport
template <typename ResultT>
[[nodiscard]] bool local_solve_acceptable(const ResultT& result) noexcept
{
    if constexpr (ConvergenceReport<ResultT>) {
        if (result.converged) {
            return true;
        }
        if constexpr (StallReport<ResultT>) {
            return is_stalled(
                result.residual_norm,
                result.newton_correction_norm,
                result.solution_norm);
        } else {
            return false;
        }
    } else {
        return true;
    }
}

/// Reports a local solve that local_solve_acceptable() rejects.
///
/// Reads num_iter and residual_norm from the result when present (0 and NaN otherwise).
///
/// \param where   name of the local update, first in the message
/// \param result  the rejected result
/// \throws fall_n::util::DomainError  always (see detail::throw_failure)
template <typename ResultT>
[[noreturn]] void throw_failure(
    std::string_view where,
    const ResultT& result)
{
    int iterations = 0;
    double residual_norm = std::numeric_limits<double>::quiet_NaN();
    if constexpr (IterationReport<ResultT>) {
        iterations = static_cast<int>(result.num_iter);
    }
    if constexpr (ResidualReport<ResultT>) {
        residual_norm = static_cast<double>(result.residual_norm);
    }
    detail::throw_failure(where, iterations, residual_norm);
}

/// Newton's method for a PointProblem, with injected linear solve and step control.
///
/// From x₀ = initial_guess, each iteration evaluates r(x); it stops with converged = true when
/// residual_norm(r) < max(atol, rtol·scale), with scale the residual_scale of the problem, and
/// otherwise solves (∂r/∂x) Δx = −r with the linear policy, scales Δx with the step-control
/// policy, adds it to x and projects x through the problem. After MaxIterations corrections, or
/// at a zero step, which would repeat the same iterate, it evaluates the residual once more;
/// when that is still not below the tolerance it also records the norm of the Newton correction
/// and of x at the returned iterate for local_solve_acceptable. With the exact Jacobian the
/// iteration converges quadratically near a regular root [Deuflhard2011_NewtonMethods]. solve
/// does not throw on non-convergence: the caller decides with local_solve_acceptable.
///
/// \tparam MaxIterations       iteration cap, > 0 (checked at compile time)
/// \tparam LinearSolvePolicyT  models LinearSolver for the problem's types; DirectSolver by
///                             default
/// \tparam StepControlPolicyT  models StepControl for the problem; FullStep by default
template <
    int MaxIterations = 20,
    typename LinearSolvePolicyT = DirectSolver,
    typename StepControlPolicyT = FullStep
>
struct Newton {
    static_assert(MaxIterations > 0, "Newton needs MaxIterations > 0");

    /// Linear-solve policy that computes Δx.
    [[no_unique_address]] LinearSolvePolicyT linear{};
    /// Step-control policy that scales Δx.
    [[no_unique_address]] StepControlPolicyT control{};
    /// Absolute tolerance on Problem::residual_norm, in the residual's units; the floor of the
    /// tolerance, and all of it for a problem without residual_scale.
    ///
    /// The default 1e-12 suits residuals of order one.
    double atol{1e-12};
    /// Tolerance relative to the problem's residual_scale [-].
    ///
    /// The default 1e-14 is about ten times the round-off of evaluating a residual of that
    /// scale, so the iteration ends by convergence and not at its cap, and the root is as good
    /// as the arithmetic allows.
    double rtol{1e-14};

    /// Solves r(x) = 0 for one material point.
    ///
    /// \param problem   the local problem
    /// \param relation  the constitutive relation the problem evaluates
    /// \param context   data fixed during the solve
    /// \return the iterate, convergence flag, corrections applied and residual norm, plus the
    ///         stall data when the iteration ends without convergence
    template <typename Problem, typename Relation, typename ContextT>
        requires PointProblem<Problem, Relation, ContextT> &&
                 LinearSolver<
                     LinearSolvePolicyT,
                     typename Problem::unknown_type,
                     typename Problem::jacobian_type,
                     typename Problem::residual_type> &&
                 StepControl<
                     StepControlPolicyT,
                     Problem,
                     Relation,
                     ContextT>
    [[nodiscard]] auto solve(
        const Problem& problem,
        const Relation& relation,
        const ContextT& context) const
        -> PointReport<typename Problem::unknown_type>
    {
        using UnknownT = typename Problem::unknown_type;

        const double tolerance =
            std::max(atol, rtol * detail::residual_scale(problem, relation, context));

        UnknownT unknown = problem.initial_guess(relation, context);
        PointReport<UnknownT> out{};
        out.solution = unknown;

        int iter = 0;
        for (; iter < MaxIterations; ++iter) {
            const auto residual = problem.residual(relation, context, unknown);
            const double residual_norm = problem.residual_norm(residual);

            out.num_iter = iter;
            out.residual_norm = residual_norm;
            if (residual_norm < tolerance) {
                out.converged = true;
                out.solution = unknown;
                return out;
            }

            const auto jacobian = problem.jacobian(relation, context, unknown);
            const auto delta_unknown =
                linear.solve(jacobian, residual);
            const auto controlled_delta =
                control.compute(
                    problem, relation, context, unknown, delta_unknown, residual_norm);
            if (detail::norm(controlled_delta) == 0.0) {
                break;
            }
            detail::advance(unknown, controlled_delta);
            unknown = detail::project(problem, unknown);
        }

        const auto residual = problem.residual(relation, context, unknown);
        out.solution = unknown;
        out.residual_norm = problem.residual_norm(residual);
        out.converged = out.residual_norm < tolerance;
        out.num_iter = iter;
        if (!out.converged) {
            // The Newton correction at the returned iterate estimates its
            // distance to the root (see local_solve_acceptable).
            const auto jacobian = problem.jacobian(relation, context, unknown);
            out.newton_correction_norm = detail::norm(
                linear.solve(jacobian, residual));
            out.solution_norm = detail::norm(unknown);
        }
        return out;
    }
};

}  // namespace fall_n::mat
