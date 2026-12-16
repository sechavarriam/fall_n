#ifndef FALL_N_SRC_ANALYSIS_BORDERED_MIXED_CONTROL_NEWTON_HH
#define FALL_N_SRC_ANALYSIS_BORDERED_MIXED_CONTROL_NEWTON_HH

// =============================================================================
//  BorderedMixedControlNewton
// =============================================================================
//
//  This is the second-generation mixed-control kernel behind the lightweight
//  observable arc-length wrapper.  Instead of accepting/rejecting an already
//  converged Dirichlet step, it solves the augmented Newton system
//
//      [ K   r_l ] [du] = -[R]
//      [ g^T c_l ] [dl]   [c]
//
//  where R(u, lambda) is the equilibrium residual and c(u, lambda) is a scalar
//  mixed-control constraint.  The caller owns the physics: c may be a true
//  Crisfield/Riks arc constraint, a displacement/reaction mixed constraint, or
//  a local-model continuation observable.  This header owns only the typed
//  algebra, convergence bookkeeping, and an optional merit line search.
//
//  Keeping this kernel independent of PETSc makes it cheap to test and keeps
//  the future PETSc integration honest: the same callbacks can later be backed
//  by Mat/Vec/KSP without changing the mathematical contract.
//
// =============================================================================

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

enum class NewtonStatus {
    converged,
    max_iter,
    invalid_input,
    singular,
    search_failed
};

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

[[nodiscard]] constexpr std::string_view to_string(NewtonStatus status) noexcept
{
    return fall_n::util::to_string(status);
}

}  // namespace fall_n::solve::bordered

namespace fall_n::solve::bordered::detail {

struct DenseState {
    Eigen::VectorXd u{};
    double lambda{0.0};
};

struct DenseSystem {
    Eigen::VectorXd residual{};
    Eigen::MatrixXd K_T{};
    Eigen::VectorXd dr_dlambda{};
    Eigen::VectorXd dc_du{};
    double constraint{0.0};
    double dc_dlambda{0.0};
};

struct BorderedMixedControlNewtonSettings {
    int max_iter{30};
    double atol{1.0e-10};
    double constraint_atol{1.0e-10};
    double step_atol{1.0e-12};
    bool line_search_enabled{true};
    int max_line_search_cutbacks{10};
    double cut_factor{0.5};
    double min_alpha{1.0e-4};
    double armijo{1.0e-4};
};

}  // namespace fall_n::solve::bordered::detail

namespace fall_n::solve::bordered {

struct Iteration {
    int iter{0};
    double residual_norm{0.0};
    double constraint{0.0};
    double correction{0.0};
    double dlambda{0.0};
    double alpha{1.0};
};

}  // namespace fall_n::solve::bordered

namespace fall_n::solve::bordered::detail {

struct DenseReport {
    NewtonStatus status{
        NewtonStatus::invalid_input};
    DenseState state{};
    int num_iter{0};
    double residual_norm{0.0};
    double constraint{0.0};
    double correction{0.0};
    std::vector<Iteration> history{};

    [[nodiscard]] bool is_converged() const noexcept
    {
        return status == NewtonStatus::converged;
    }
};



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

[[nodiscard]] inline double merit(
    const DenseSystem& e)
{
    return e.residual.squaredNorm() + e.constraint * e.constraint;
}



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
            // Armijo test on the merit m = ||R||^2 + c^2. The step solves the
            // full bordered system J s = -[R; c], so the slope of m along s is
            // 2 [R; c]^T J s = -2 m(0). A trial length a is accepted when
            // m(a) <= (1 - 2 merit_decrease a) m(0).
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

#endif // FALL_N_SRC_ANALYSIS_BORDERED_MIXED_CONTROL_NEWTON_HH
