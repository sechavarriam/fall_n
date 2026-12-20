// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The compile-time contract of a constitutive local problem r(x) = 0 at one material point,
/// the concept PointProblem, and the helpers in mat::detail that the Newton solver uses on
/// scalar and fixed-size vector unknowns (norm, residual scale, update and projection).
/// The scalar plastic consistency equation and the finite-strain damage update model it.

#include <cmath>
#include <concepts>
#include <type_traits>
#include <utility>

namespace fall_n::mat {

/// A local nonlinear problem r(x) = 0 at one material point.
///
/// The problem declares unknown_type (x, a scalar or fixed-size vector), residual_type (r) and
/// jacobian_type (∂r/∂x), and provides initial_guess(relation, context) for x₀,
/// residual(relation, context, x) for r(x), jacobian(relation, context, x) for ∂r/∂x at x, and
/// residual_norm(r), the norm the solver compares with its tolerance. The context holds what
/// stays fixed during the solve, such as the trial state and the committed state. A problem
/// may also provide project(x), which returns the iterate mapped back to its admissible set after
/// each update (see detail::project), and residual_scale(relation, context), the size of r in its
/// own units, against which the solver judges convergence (see detail::residual_scale).
///
/// \tparam Problem   the local problem
/// \tparam Relation  the constitutive relation the problem evaluates
/// \tparam Context  the context type of the solve
template <typename Problem, typename Relation, typename Context>
concept PointProblem = requires(const Problem& problem,
                                const Relation& relation,
                                const Context& context,
                                const typename Problem::unknown_type& unknown,
                                const typename Problem::residual_type& residual) {
    typename Problem::unknown_type;
    typename Problem::residual_type;
    typename Problem::jacobian_type;

    { problem.initial_guess(relation, context) } -> std::same_as<typename Problem::unknown_type>;
    {
        problem.residual(relation, context, unknown)
    } -> std::same_as<typename Problem::residual_type>;
    {
        problem.jacobian(relation, context, unknown)
    } -> std::same_as<typename Problem::jacobian_type>;
    { problem.residual_norm(residual) } -> std::convertible_to<double>;
};

/// Local problem that gives the scale of its residual through residual_scale(relation,
/// context), on a const problem, in the residual's own units.
///
/// The solvers judge convergence against max(atol, rtol·scale) (detail::residual_scale); a
/// problem without the member leaves them with their absolute tolerance.
///
/// \tparam Problem   the local problem
/// \tparam Relation  the constitutive relation the problem evaluates
/// \tparam Context  the context type of the solve
template <typename Problem, typename Relation, typename Context>
concept ScaledProblem =
    requires(const Problem& problem, const Relation& relation, const Context& context) {
        problem.residual_scale(relation, context);
    };

/// Local problem that maps an iterate x of type Unknown back to its admissible set: project(x),
/// on a const problem, returns the projected iterate as an Unknown.
///
/// The solvers replace every iterate by its projection (detail::project); a problem without the
/// member leaves the iterate unchanged.
///
/// \tparam Problem   the local problem
/// \tparam Unknown  the unknown type of the problem
template <typename Problem, typename Unknown>
concept ProjectedProblem = requires(const Problem& problem, const Unknown& unknown) {
    { problem.project(unknown) } -> std::same_as<Unknown>;
};

namespace detail {

/// Whether T, without cv and reference qualifiers, is arithmetic; selects the scalar branch.
template <typename T>
concept Scalar = std::is_arithmetic_v<std::remove_cvref_t<T>>;

/// Euclidean norm of a local unknown or of a correction to it.
template <typename T>
[[nodiscard]] inline double norm(const T& value)
{
    if constexpr (Scalar<T>) {
        return std::abs(value);
    } else {
        return value.norm();
    }
}

/// Applies a step to the unknown, x ← x + Δx.
template <typename Unknown>
inline void advance(Unknown& unknown, const Unknown& delta_unknown)
{
    unknown += delta_unknown;
}

/// Value of problem.residual_scale(relation, context) when the problem declares it, in the
/// residual's units; 0 otherwise, which leaves the solver with its absolute tolerance.
template <typename Problem, typename Relation, typename Context>
[[nodiscard]] inline double
residual_scale(const Problem& problem, const Relation& relation, const Context& context)
{
    if constexpr (ScaledProblem<Problem, Relation, Context>) {
        return problem.residual_scale(relation, context);
    } else {
        return 0.0;
    }
}

/// Projection of an iterate: problem.project(x) when the problem declares it, x otherwise.
template <typename Problem, typename Unknown>
[[nodiscard]] inline Unknown project(const Problem& problem, const Unknown& unknown)
{
    if constexpr (ProjectedProblem<Problem, Unknown>) {
        return problem.project(unknown);
    } else {
        return unknown;
    }
}

} // namespace detail

} // namespace fall_n::mat
