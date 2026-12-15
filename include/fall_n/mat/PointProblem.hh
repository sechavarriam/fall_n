#pragma once

/// \file
/// The compile-time contract of a constitutive local problem r(x) = 0 at one material point,
/// the concept PointProblem, and the helpers in mat::detail that the Newton solver uses on
/// scalar and fixed-size vector unknowns (norms, linearized update, update and projection).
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
/// may also provide project(x), which maps an iterate back to its admissible set after each
/// update (see detail::project), and residual_scale(relation, context), the size of r in its
/// own units, against which the solver judges convergence (see detail::residual_scale).
///
/// \tparam Problem   the local problem
/// \tparam Relation  the constitutive relation the problem evaluates
/// \tparam ContextT  the context type of the solve
template <typename Problem, typename Relation, typename ContextT>
concept PointProblem = requires(
    const Problem& problem,
    const Relation& relation,
    const ContextT& context,
    const typename Problem::unknown_type& unknown,
    const typename Problem::residual_type& residual)
{
    typename Problem::unknown_type;
    typename Problem::residual_type;
    typename Problem::jacobian_type;

    { problem.initial_guess(relation, context) }
        -> std::same_as<typename Problem::unknown_type>;
    { problem.residual(relation, context, unknown) }
        -> std::same_as<typename Problem::residual_type>;
    { problem.jacobian(relation, context, unknown) }
        -> std::same_as<typename Problem::jacobian_type>;
    { problem.residual_norm(residual) } -> std::convertible_to<double>;
};

namespace detail {

/// Whether T, without cv and reference qualifiers, is arithmetic; selects the scalar branch.
template <typename T>
concept Scalar = std::is_arithmetic_v<std::remove_cvref_t<T>>;

/// Default residual norm: |r| for a scalar, the Euclidean norm for a vector. The Newton
/// solver calls Problem::residual_norm instead.
template <typename ResidualT>
[[nodiscard]] inline double residual_norm(const ResidualT& residual)
{
    if constexpr (Scalar<ResidualT>) {
        return std::abs(residual);
    } else {
        return residual.norm();
    }
}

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

/// Newton correction Δx = −(∂r/∂x)⁻¹ r by division or full-pivot LU, the computation of
/// DirectSolver; the Newton solver calls its LinearSolver policy instead.
template <typename UnknownT, typename JacobianT, typename ResidualT>
[[nodiscard]] inline UnknownT solve_linearized_update(
    const JacobianT& jacobian,
    const ResidualT& residual)
{
    if constexpr (Scalar<UnknownT>) {
        return -residual / jacobian;
    } else {
        return jacobian.fullPivLu().solve(-residual);
    }
}

/// Applies a step to the unknown, x ← x + Δx.
template <typename UnknownT>
inline void advance(UnknownT& unknown, const UnknownT& delta_unknown)
{
    unknown += delta_unknown;
}

/// Value of problem.residual_scale(relation, context) when the problem declares it, in the
/// residual's units; 0 otherwise, which leaves the solver with its absolute tolerance.
template <typename Problem, typename Relation, typename ContextT>
[[nodiscard]] inline double residual_scale(
    const Problem& problem,
    const Relation& relation,
    const ContextT& context)
{
    if constexpr (requires { problem.residual_scale(relation, context); }) {
        return problem.residual_scale(relation, context);
    } else {
        return 0.0;
    }
}

/// Calls problem.project(x) when the problem declares it; leaves x unchanged otherwise.
template <typename Problem, typename UnknownT>
inline void project(const Problem& problem, UnknownT& unknown)
{
    if constexpr (requires { problem.project(unknown); }) {
        problem.project(unknown);
    }
}

}  // namespace detail

}  // namespace fall_n::mat
