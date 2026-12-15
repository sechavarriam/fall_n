#ifndef FALL_N_LOCAL_NONLINEAR_PROBLEM_HH
#define FALL_N_LOCAL_NONLINEAR_PROBLEM_HH

#include <cmath>
#include <concepts>
#include <type_traits>
#include <utility>

// =============================================================================
//  LocalNonlinearProblem.hh
// =============================================================================
//
//  General compile-time contract for constitutive local problems of the form
//
//      R(x) = 0,
//
//  where:
//    - x is a local unknown (scalar or fixed-size vector),
//    - R is the local residual,
//    - K = dR/dx is the local Jacobian / consistent linearization.
//
//  The important point is architectural, not algorithmic: finite-strain
//  plasticity, damage, viscoplasticity, and capped models all differ mainly in
//  the definition of x, R, and K.  The nonlinear solver should therefore act on
//  an abstract local problem, not directly on a specific J2 scalar equation.
//
//  The current small-strain radial return is then just one instantiation:
//
//      x = Δγ \in R
//      R(x) = scalar consistency equation
//      K(x) = scalar derivative
//
//  Future finite-strain models can promote x to a fixed-size vector containing,
//  for example, a plastic multiplier plus internal tensorial variables, while
//  reusing the same solver and type-erased constitutive boundary.
//
// =============================================================================

namespace fall_n::mat {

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

template <typename T>
concept Scalar = std::is_arithmetic_v<std::remove_cvref_t<T>>;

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

template <typename UnknownT>
inline void advance(UnknownT& unknown, const UnknownT& delta_unknown)
{
    unknown += delta_unknown;
}

template <typename Problem, typename UnknownT>
inline void project(const Problem& problem, UnknownT& unknown)
{
    if constexpr (requires { problem.project(unknown); }) {
        problem.project(unknown);
    }
}

}  // namespace detail

}  // namespace fall_n::mat

#endif // FALL_N_LOCAL_NONLINEAR_PROBLEM_HH
