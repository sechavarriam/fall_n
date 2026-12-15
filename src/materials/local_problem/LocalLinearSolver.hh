#ifndef FALL_N_LOCAL_LINEAR_SOLVER_HH
#define FALL_N_LOCAL_LINEAR_SOLVER_HH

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
/// \tparam UnknownT   type of the unknown x and of Δx: double or a fixed-size Eigen vector
/// \tparam JacobianT  type of ∂r/∂x: double or a square Eigen matrix
/// \tparam ResidualT  type of r: double or an Eigen vector
template <typename Solver, typename UnknownT, typename JacobianT, typename ResidualT>
concept LinearSolver = requires(
    const Solver& solver,
    const JacobianT& jacobian,
    const ResidualT& residual)
{
    { solver.solve(jacobian, residual) } -> std::same_as<UnknownT>;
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
    template <typename JacobianT, typename ResidualT>
    [[nodiscard]] auto solve(
        const JacobianT& jacobian,
        const ResidualT& residual) const
    {
        if constexpr (std::is_arithmetic_v<std::remove_cvref_t<ResidualT>>) {
            return -residual / jacobian;
        } else {
            return jacobian.fullPivLu().solve(-residual).eval();
        }
    }
};

}  // namespace fall_n::mat

#endif // FALL_N_LOCAL_LINEAR_SOLVER_HH
