#pragma once

/// \file
/// Dense Eigen kernel of the bordered Newton iteration for mixed load and displacement control,
/// the algebra the PETSc kernel of bordered/newton.hh follows; only its own test calls it. Holds
/// NewtonStatus, Iteration, and in detail DenseState, DenseSystem, DenseReport, dense_newton and
/// BorderedMixedControlNewtonSettings. Sources: [Keller1977_NumericalBifurcationEigenvalue],
/// [Govaerts2000_NumericalBifurcations, Ch. 3] (bordered system), [Armijo1966_Minimization].

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string_view>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/util/Label.hh>

namespace fall_n::solve::bordered {

/// Outcome of one bordered Newton solve, shared by the dense and the PETSc kernels.
enum class NewtonStatus {
    converged,      ///< ‖r‖₂ and |c| met their tolerances (directly or through the step test)
    max_iter,       ///< the iteration budget ran out without convergence
    invalid_input,  ///< empty or zero-length unknowns, or an evaluation that failed or had
                    ///< inconsistent sizes or a non-finite scalar entry
    singular,       ///< the bordered matrix could not be solved (rank deficiency in the dense
                    ///< kernel, a negative KSPConvergedReason in the PETSc kernel)
    search_failed   ///< no trial step length passed the line-search acceptance test
};

/// Label table of NewtonStatus, the text that to_string writes for each value.
///
/// The labels are part of the output format of the drivers that report a bordered solve, so
/// they stay fixed even where they differ from the enumerator names.
[[nodiscard]] constexpr std::array<fall_n::util::Label<NewtonStatus>, 5> labels(NewtonStatus) noexcept
{
    using enum NewtonStatus;
    return {{{converged, "converged"},
             {max_iter, "max_iterations"},
             {invalid_input, "invalid_evaluation"},
             {singular, "singular_augmented_system"},
             {search_failed, "line_search_failed"}}};
}
static_assert(fall_n::util::is_complete(labels(NewtonStatus{})));

/// Label of a NewtonStatus value, taken from labels(NewtonStatus).
[[nodiscard]] constexpr std::string_view to_string(NewtonStatus status) noexcept
{
    return fall_n::util::to_string(status);
}

}  // namespace fall_n::solve::bordered

namespace fall_n::solve::bordered::detail {

/// Point (u, λ) of the dense kernel: the unknowns and the continuation parameter.
struct DenseState {
    Eigen::VectorXd u{};   ///< unknown vector u, [L] for translations and [rad] for rotations
    double lambda{0.0};    ///< continuation unknown λ, a load factor or control parameter [-]
};

/// Residual, constraint and their derivatives at a state, the blocks of the dense bordered system.
///
/// With n unknowns the kernel assembles and solves
///
///     [ K_T        ∂r/∂λ ] [ Δu ]     [ r ]
///     [ (∂c/∂u)ᵀ   ∂c/∂λ ] [ Δλ ] = − [ c ]
///
/// For load control r = f_int(u) − λ f, so the column ∂r/∂λ is −f.
struct DenseSystem {
    Eigen::VectorXd residual{};    ///< residual r(u, λ) = f_int − f_ext, length n [F]
    Eigen::MatrixXd K_T{};         ///< tangent stiffness ∂r/∂u, n × n [F/L]
    Eigen::VectorXd dr_dlambda{};  ///< column ∂r/∂λ, length n [F]
    Eigen::VectorXd dc_du{};       ///< gradient ∂c/∂u of the constraint, length n
    double constraint{0.0};        ///< scalar constraint c(u, λ) of the control, zero on the path
    double dc_dlambda{0.0};        ///< corner entry ∂c/∂λ
};

/// Iteration limits, tolerances and line-search parameters of dense_newton.
///
/// dense_newton clamps every value into the range stated on its member before it uses it.
struct BorderedMixedControlNewtonSettings {
    int max_iter{30};                  ///< Newton iterations allowed, at least 1
    double atol{1.0e-10};              ///< absolute tolerance on ‖r‖₂ [F]
    double constraint_atol{1.0e-10};   ///< absolute tolerance on |c|
    double step_atol{1.0e-12};         ///< tolerance on ‖(Δu, Δλ)‖₂ of the step test
    bool line_search_enabled{true};    ///< false takes every full step, α = 1
    int max_line_search_cutbacks{10};  ///< cuts of α after the full step, at least 0
    double cut_factor{0.5};            ///< multiplier β of α per cut, clamped to [0.05, 0.95] [-]
    double min_alpha{1.0e-4};          ///< smallest α tried, clamped to [1e-12, 1] [-]
    double armijo{1.0e-4};             ///< sufficient-decrease constant c₁, clamped to [0, 0.5] [-]
};

}  // namespace fall_n::solve::bordered::detail

namespace fall_n::solve::bordered {

/// Diagnostics of one Newton iteration that applied an update, shared by both kernels.
///
/// The norms belong to the iterate before the update; the step entries are those of the solved
/// bordered step before the line-search factor α scales it.
struct Iteration {
    int iter{0};                ///< one-based index of the iteration
    double residual_norm{0.0};  ///< ‖r‖₂ before the update [F]
    double constraint{0.0};     ///< |c| before the update
    double correction{0.0};     ///< ‖(Δu, Δλ)‖₂ of the solved step, mixing [L] and [-]
    double dlambda{0.0};        ///< |Δλ| of the solved step [-]
    double alpha{1.0};          ///< step fraction α that the line search accepted [-]
};

}  // namespace fall_n::solve::bordered

namespace fall_n::solve::bordered::detail {

/// Result of dense_newton: status, final state, last norms and the per-iteration history.
struct DenseReport {
    NewtonStatus status{
        NewtonStatus::invalid_input};  ///< outcome of the solve
    DenseState state{};                ///< last accepted state (u, λ)
    int num_iter{0};                   ///< iterations completed before the stop
    double residual_norm{0.0};         ///< last computed ‖r‖₂ [F]
    double constraint{0.0};            ///< last computed |c|
    double correction{0.0};            ///< ‖(Δu, Δλ)‖₂ of the last solved step
    std::vector<Iteration> history{};  ///< one entry per applied update

    /// True when status is NewtonStatus::converged.
    [[nodiscard]] bool is_converged() const noexcept
    {
        return status == NewtonStatus::converged;
    }
};



/// Tells whether a dense evaluation has the sizes of an n-unknown problem and finite scalars.
///
/// The entries of the vectors and of K_T are not checked for finiteness.
///
/// \param e  evaluation to check
/// \param n  number of unknowns
/// \return true when n > 0, every block has size n (K_T n × n), and c and ∂c/∂λ are finite
[[nodiscard]] inline bool is_valid(
    const DenseSystem& e,
    Eigen::Index n)
{
    return n > 0 &&
           e.residual.size() == n &&
           e.K_T.rows() == n &&
           e.K_T.cols() == n &&
           e.dr_dlambda.size() == n &&
           e.dc_du.size() == n &&
           std::isfinite(e.constraint) &&
           std::isfinite(e.dc_dlambda);
}

/// Merit function of the line search, m = ‖r‖₂² + c².
///
/// The two terms carry the units of r² and of c², so the scaling the caller gives c sets their
/// relative weight.
[[nodiscard]] inline double merit(
    const DenseSystem& e)
{
    return e.residual.squaredNorm() + e.constraint * e.constraint;
}



/// Solves r(u, λ) = 0 and c(u, λ) = 0 by Newton iteration on the dense bordered system.
///
/// Each iteration evaluates the state and solves
///
///     [ K_T        ∂r/∂λ ] [ Δu ]     [ r ]
///     [ (∂c/∂u)ᵀ   ∂c/∂λ ] [ Δλ ] = − [ c ]
///
/// [Keller1977_NumericalBifurcationEigenvalue], [Govaerts2000_NumericalBifurcations, Ch. 3].
/// The right-hand side is −[r; c] and the column is ∂r/∂λ as the evaluator gives it, so for load
/// control (r = f_int − λ f) it is −f. When K_T is regular the solution equals the block
/// elimination
///
///     K_T δu_r = −r,   K_T δu_λ = −∂r/∂λ,
///     Δλ = −(c + (∂c/∂u)ᵀ δu_r) / (∂c/∂λ + (∂c/∂u)ᵀ δu_λ),   Δu = δu_r + Δλ δu_λ,
///
/// but the kernel factors the whole (n + 1) × (n + 1) matrix with full-pivot LU instead, which
/// stays regular at a limit point where K_T is singular and the bordered matrix is not.
///
/// The line search tries α = 1, β, β², … (β = cut_factor) and accepts the first α with
///
///     m(u + α Δu, λ + α Δλ) ≤ (1 − 2 c₁ α) m(u, λ),   m = ‖r‖₂² + c²,
///
/// the Armijo condition [Armijo1966_Minimization] with the slope −2 m: the step solves
/// J s = −[r; c] for the Jacobian J of (r, c), so dm/dα = 2 [r; c]ᵀ J s = −2 m at α = 0. The
/// slope is exact only when the evaluator returns the exact Jacobian. With c₁ = 0 the test
/// accepts any non-increase of m. A trial whose evaluation is invalid counts as rejected. The
/// search stops after max_line_search_cutbacks cuts or when α falls below min_alpha.
///
/// The loop stops as converged when ‖r‖₂ ≤ atol and |c| ≤ constraint_atol at the start of an
/// iteration, or after an update when ‖(Δu, Δλ)‖₂ ≤ step_atol, ‖r‖₂ ≤ 10 atol and
/// |c| ≤ 10 constraint_atol, with r and c of the iterate before that update. After max_iter
/// iterations it evaluates once more and reports converged or max_iter.
///
/// \tparam EvaluatorT callable as DenseSystem(const DenseState&) (no concept constrains it);
///                    exceptions it throws propagate
/// \param initial_state  starting point (u₀, λ₀), moved into the report
/// \param evaluator      returns r, K_T, ∂r/∂λ, c, ∂c/∂u and ∂c/∂λ at a state
/// \param settings       limits and tolerances, clamped as stated on their members
/// \return the report; its state is the last accepted point, and on convergence by the step
///         test its norms belong to the iterate before the last update
template <typename EvaluatorT>
[[nodiscard]] DenseReport
dense_newton(
    DenseState initial_state,
    EvaluatorT&& evaluator,
    BorderedMixedControlNewtonSettings settings = {})
{
    DenseReport result;
    result.state = std::move(initial_state);
    settings.max_iter = std::max(settings.max_iter, 1);
    settings.max_line_search_cutbacks =
        std::max(settings.max_line_search_cutbacks, 0);
    settings.cut_factor =
        std::clamp(settings.cut_factor, 0.05, 0.95);
    settings.min_alpha =
        std::clamp(settings.min_alpha, 1.0e-12, 1.0);
    settings.armijo = std::clamp(settings.armijo, 0.0, 0.5);

    const auto n = result.state.u.size();
    if (n <= 0) {
        result.status = NewtonStatus::invalid_input;
        return result;
    }

    for (int iter = 0; iter < settings.max_iter; ++iter) {
        auto eval = evaluator(result.state);
        if (!is_valid(eval, n)) {
            result.status =
                NewtonStatus::invalid_input;
            return result;
        }

        const double residual_norm = eval.residual.norm();
        const double constraint_abs = std::abs(eval.constraint);
        if (residual_norm <= settings.atol &&
            constraint_abs <= settings.constraint_atol)
        {
            result.status = NewtonStatus::converged;
            result.num_iter = iter;
            result.residual_norm = residual_norm;
            result.constraint = constraint_abs;
            result.correction = 0.0;
            return result;
        }

        Eigen::MatrixXd augmented =
            Eigen::MatrixXd::Zero(n + 1, n + 1);
        augmented.topLeftCorner(n, n) = eval.K_T;
        augmented.topRightCorner(n, 1) = eval.dr_dlambda;
        augmented.bottomLeftCorner(1, n) =
            eval.dc_du.transpose();
        augmented(n, n) = eval.dc_dlambda;

        Eigen::VectorXd rhs(n + 1);
        rhs.head(n) = -eval.residual;
        rhs[n] = -eval.constraint;

        // Rank test with Eigen's default threshold.
        const Eigen::FullPivLU<Eigen::MatrixXd> lu(augmented);
        if (!lu.isInvertible()) {
            result.status =
                NewtonStatus::singular;
            result.num_iter = iter;
            result.residual_norm = residual_norm;
            result.constraint = constraint_abs;
            return result;
        }

        const Eigen::VectorXd step = lu.solve(rhs);
        const Eigen::VectorXd du = step.head(n);
        const double dlambda = step[n];
        const double correction_norm =
            std::hypot(du.norm(), std::abs(dlambda));

        double alpha = 1.0;
        if (settings.line_search_enabled) {
            // Armijo test on m = ||r||^2 + c^2 with the slope -2 m(0) of the full bordered
            // step; a trial length a is accepted when m(a) <= (1 - 2 armijo a) m(0).
            const double old_merit = merit(eval);
            bool accepted = false;
            for (int cutback = 0;
                 cutback <= settings.max_line_search_cutbacks;
                 ++cutback)
            {
                DenseState trial = result.state;
                trial.u += alpha * du;
                trial.lambda += alpha * dlambda;
                const auto trial_eval = evaluator(trial);
                if (is_valid(
                        trial_eval, n))
                {
                    const double trial_merit =
                        merit(trial_eval);
                    const double target =
                        (1.0 - 2.0 * settings.armijo * alpha) *
                        old_merit;
                    if (trial_merit <= target) {
                        accepted = true;
                        break;
                    }
                }

                alpha *= settings.cut_factor;
                if (alpha < settings.min_alpha) {
                    break;
                }
            }

            if (!accepted) {
                result.status =
                    NewtonStatus::search_failed;
                result.num_iter = iter;
                result.residual_norm = residual_norm;
                result.constraint = constraint_abs;
                result.correction = correction_norm;
                return result;
            }
        }

        result.state.u += alpha * du;
        result.state.lambda += alpha * dlambda;
        result.history.push_back(
            Iteration{
                .iter = iter + 1,
                .residual_norm = residual_norm,
                .constraint = constraint_abs,
                .correction = correction_norm,
                .dlambda = std::abs(dlambda),
                .alpha = alpha});
        result.num_iter = iter + 1;
        result.residual_norm = residual_norm;
        result.constraint = constraint_abs;
        result.correction = correction_norm;

        // Step test: a vanishing step near the tolerances ends the loop.
        if (correction_norm <= settings.step_atol &&
            residual_norm <= 10.0 * settings.atol &&
            constraint_abs <= 10.0 * settings.constraint_atol)
        {
            result.status = NewtonStatus::converged;
            return result;
        }
    }

    const auto eval = evaluator(result.state);
    if (is_valid(
            eval, result.state.u.size()))
    {
        result.residual_norm = eval.residual.norm();
        result.constraint = std::abs(eval.constraint);
        if (result.residual_norm <= settings.atol &&
            result.constraint <= settings.constraint_atol)
        {
            result.status = NewtonStatus::converged;
            return result;
        }
    }
    result.status = NewtonStatus::max_iter;
    return result;
}

}  // namespace fall_n::solve::bordered::detail
