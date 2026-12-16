#ifndef FALL_N_SRC_ANALYSIS_PETSC_BORDERED_MIXED_CONTROL_NEWTON_HH
#define FALL_N_SRC_ANALYSIS_PETSC_BORDERED_MIXED_CONTROL_NEWTON_HH

// =============================================================================
//  PetscBorderedMixedControlNewton
// =============================================================================
//
//  PETSc/KSP backend for the second-generation mixed-control continuation seam.
//  The dense Eigen kernel in BorderedMixedControlNewton.hh fixes the algebraic
//  contract; this header executes the same bordered Newton correction with
//  PETSc Vec/Mat/KSP objects:
//
//      [ K   r_lambda ] [du]      -[R]
//      [ g^T c_lambda ] [dlambda] = -[c]
//
//  The caller owns the physical residual, tangent, load column and scalar
//  constraint.  This layer owns only:
//
//    - explicit assembly of the bordered linear system,
//    - KSP configuration and diagnostics,
//    - state updates and optional merit line-search,
//    - a narrow contract that can be reused by global XFEM, FE2 locals, or
//      future dynamic mixed-control steps.
//
//  The implementation intentionally assembles an explicit AIJ bordered matrix
//  instead of hiding the row/column in ad-hoc callbacks.  That is a little less
//  clever, but it is inspectable, debuggable, and maps directly to PETSc
//  preconditioning experiments (LU for small validation runs, field-split or
//  Schur complement for larger multiscale batches).
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mpi.h>
#include <petscksp.h>

#include "BorderedMixedControlNewton.hh"
#include "../petsc/PetscRaii.hh"
#include <fall_n/util/DomainError.hh>

namespace fall_n::solve::bordered {

struct State {
    Vec u{nullptr};
    double lambda{0.0};
};

struct System {
    petsc::OwnedVec residual{};
    petsc::OwnedMat K_T{};
    petsc::OwnedVec dr_dlambda{};
    petsc::OwnedVec dc_du{};
    double constraint{0.0};
    double dc_dlambda{0.0};
};

enum class Merit {
    full,
    residual
};

struct NewtonOptions {
    int max_iter{30};
    double atol{1.0e-10};
    double constraint_atol{1.0e-10};
    double step_atol{1.0e-12};

    bool line_search_enabled{true};
    int max_line_search_cutbacks{10};
    double cut_factor{0.5};
    double min_alpha{1.0e-4};
    int extra_trials{0};
    double armijo{1.0e-4};
    Merit merit{
        Merit::full};
    bool accept_best_line_search_trial{false};
    double best_growth{0.0};

    std::string ksp_type{KSPPREONLY};
    std::string pc_type{PCLU};
    double ksp_rtol{1.0e-12};
    double ksp_atol{1.0e-14};
    int ksp_max_iterations{1000};
    bool reuse_preconditioner{false};

    // ── Levenberg-Marquardt regularization of the K block (iteration-level) ──
    //  When enabled (>0), each Newton iteration shifts the tangent block of the
    //  augmented system by mu*I with mu ADAPTED per iteration: it seeds at
    //  regularization_mu_frac*||diag(K)||, escalates (x grow, capped at
    //  regularization_mu_max_frac*||diag(K)||) whenever the linear solve is
    //  singular or the line search cannot decrease the merit, and relaxes
    //  (x drop) after a clean full step.  This makes the bordered corrector cross
    //  a near-singular tangent (softening limit point) without over-damping the
    //  well-conditioned regions.  0 disables it (default) -> plain bordered Newton.
    double start{0.0};
    double cap{1.0e-1};
    double grow{4.0};
    double drop{0.25};
    int    max_raises{12};
};

struct NewtonReport {
    NewtonStatus status{
        NewtonStatus::invalid_input};
    petsc::OwnedVec u{};
    double lambda{0.0};
    int num_iter{0};
    int last_ksp_iterations{0};
    int total_ksp_iterations{0};
    KSPConvergedReason last_reason{KSP_CONVERGED_ITERATING};
    double residual_norm{0.0};
    double constraint{0.0};
    double correction{0.0};
    int num_evals{0};
    int augmented_system_allocations{0};
    std::vector<Iteration> history{};

    [[nodiscard]] bool is_converged() const noexcept
    {
        return status == NewtonStatus::converged;
    }
};

namespace detail {

[[nodiscard]] inline MPI_Comm petsc_object_comm(PetscObject obj)
{
    MPI_Comm comm = PETSC_COMM_SELF;
    FALL_N_PETSC_CHECK(PetscObjectGetComm(obj, &comm));
    return comm;
}

[[nodiscard]] inline PetscInt global_size(Vec v)
{
    PetscInt n = 0;
    FALL_N_PETSC_CHECK(VecGetSize(v, &n));
    return n;
}

[[nodiscard]] inline double norm2(Vec v)
{
    PetscReal n = 0.0;
    FALL_N_PETSC_CHECK(VecNorm(v, NORM_2, &n));
    return static_cast<double>(n);
}

[[nodiscard]] inline bool is_valid(
    const System& e,
    PetscInt n)
{
    if (n <= 0 || !e.residual || !e.K_T || !e.dr_dlambda ||
        !e.dc_du || !std::isfinite(e.constraint) ||
        !std::isfinite(e.dc_dlambda))
    {
        return false;
    }

    PetscInt r_n = 0;
    PetscInt load_n = 0;
    PetscInt grad_n = 0;
    PetscInt k_m = 0;
    PetscInt k_n = 0;
    FALL_N_PETSC_CHECK(VecGetSize(e.residual.get(), &r_n));
    FALL_N_PETSC_CHECK(VecGetSize(e.dr_dlambda.get(), &load_n));
    FALL_N_PETSC_CHECK(VecGetSize(e.dc_du.get(), &grad_n));
    FALL_N_PETSC_CHECK(MatGetSize(e.K_T.get(), &k_m, &k_n));
    return r_n == n && load_n == n && grad_n == n && k_m == n && k_n == n;
}

[[nodiscard]] inline double merit(
    const System& e,
    Merit kind)
{
    const double r = norm2(e.residual.get());
    const double residual_merit = r * r;
    if (kind == Merit::residual) {
        return residual_merit;
    }
    return residual_merit + e.constraint * e.constraint;
}

// Evaluates a state. A state outside a material's domain (fall_n::DomainError
// from the residual or tangent assembly) has no evaluation.
template <typename EvaluatorT>
[[nodiscard]] std::optional<System>
try_evaluate(EvaluatorT& evaluator, const State& state)
{
    try {
        return evaluator(state);
    } catch (const util::DomainError&) {
        return std::nullopt;
    }
}

[[nodiscard]] inline petsc::OwnedVec duplicate(Vec prototype)
{
    petsc::OwnedVec out;
    FALL_N_PETSC_CHECK(VecDuplicate(prototype, out.ptr()));
    return out;
}

[[nodiscard]] inline petsc::OwnedVec clone(Vec source)
{
    auto out = duplicate(source);
    FALL_N_PETSC_CHECK(VecCopy(source, out.get()));
    return out;
}

[[nodiscard]] inline petsc::OwnedVec create_augmented_vec(
    MPI_Comm comm,
    PetscInt n)
{
    petsc::OwnedVec out;
    FALL_N_PETSC_CHECK(VecCreate(comm, out.ptr()));
    FALL_N_PETSC_CHECK(VecSetSizes(out.get(), PETSC_DECIDE, n + 1));
    FALL_N_PETSC_CHECK(VecSetFromOptions(out.get()));
    FALL_N_PETSC_CHECK(VecSet(out.get(), 0.0));
    return out;
}

[[nodiscard]] inline petsc::OwnedMat create_augmented_mat(
    MPI_Comm comm,
    PetscInt n)
{
    petsc::OwnedMat out;
    FALL_N_PETSC_CHECK(MatCreate(comm, out.ptr()));
    FALL_N_PETSC_CHECK(
        MatSetSizes(out.get(), PETSC_DECIDE, PETSC_DECIDE, n + 1, n + 1));
    FALL_N_PETSC_CHECK(MatSetType(out.get(), MATAIJ));
    FALL_N_PETSC_CHECK(MatSetFromOptions(out.get()));
    FALL_N_PETSC_CHECK(MatSetUp(out.get()));
    FALL_N_PETSC_CHECK(
        MatSetOption(out.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    FALL_N_PETSC_CHECK(
        MatSetOption(out.get(), MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE));
    return out;
}

inline void set_last(Vec v, PetscInt n, PetscScalar value)
{
    MPI_Comm comm = petsc_object_comm(reinterpret_cast<PetscObject>(v));
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        FALL_N_PETSC_CHECK(VecSetValue(v, n, value, INSERT_VALUES));
    }
}

inline void assemble_rhs(
    const System& e,
    Vec rhs)
{
    PetscInt r0 = 0;
    PetscInt r1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(e.residual.get(), &r0, &r1));
    const PetscScalar* residual = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(e.residual.get(), &residual));
    for (PetscInt r = r0; r < r1; ++r) {
        const PetscScalar value = -residual[r - r0];
        FALL_N_PETSC_CHECK(VecSetValue(rhs, r, value, INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(e.residual.get(), &residual));
    set_last(rhs, global_size(e.residual.get()), -e.constraint);
    FALL_N_PETSC_CHECK(VecAssemblyBegin(rhs));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(rhs));
}

inline void assemble_matrix(
    const System& e,
    Mat augmented)
{
    const PetscInt n = global_size(e.residual.get());

    PetscInt k0 = 0;
    PetscInt k1 = 0;
    FALL_N_PETSC_CHECK(MatGetOwnershipRange(e.K_T.get(), &k0, &k1));
    for (PetscInt r = k0; r < k1; ++r) {
        PetscInt ncols = 0;
        const PetscInt* cols = nullptr;
        const PetscScalar* values = nullptr;
        FALL_N_PETSC_CHECK(MatGetRow(
            e.K_T.get(), r, &ncols, &cols, &values));
        if (ncols > 0) {
            FALL_N_PETSC_CHECK(MatSetValues(
                augmented, 1, &r, ncols, cols, values, INSERT_VALUES));
        }
        FALL_N_PETSC_CHECK(MatRestoreRow(
            e.K_T.get(), r, &ncols, &cols, &values));
    }

    PetscInt v0 = 0;
    PetscInt v1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(e.dr_dlambda.get(), &v0, &v1));
    const PetscScalar* load = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(e.dr_dlambda.get(), &load));
    for (PetscInt r = v0; r < v1; ++r) {
        const PetscScalar value = load[r - v0];
        FALL_N_PETSC_CHECK(
            MatSetValue(augmented, r, n, value, INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(e.dr_dlambda.get(), &load));

    PetscInt g0 = 0;
    PetscInt g1 = 0;
    FALL_N_PETSC_CHECK(
        VecGetOwnershipRange(e.dc_du.get(), &g0, &g1));
    const PetscScalar* gradient = nullptr;
    FALL_N_PETSC_CHECK(
        VecGetArrayRead(e.dc_du.get(), &gradient));
    for (PetscInt c = g0; c < g1; ++c) {
        const PetscScalar value = gradient[c - g0];
        FALL_N_PETSC_CHECK(
            MatSetValue(augmented, n, c, value, INSERT_VALUES));
    }
    FALL_N_PETSC_CHECK(
        VecRestoreArrayRead(e.dc_du.get(), &gradient));

    MPI_Comm comm = petsc_object_comm(reinterpret_cast<PetscObject>(augmented));
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        FALL_N_PETSC_CHECK(MatSetValue(
            augmented,
            n,
            n,
            static_cast<PetscScalar>(e.dc_dlambda),
            INSERT_VALUES));
    }

    FALL_N_PETSC_CHECK(MatAssemblyBegin(augmented, MAT_FINAL_ASSEMBLY));
    FALL_N_PETSC_CHECK(MatAssemblyEnd(augmented, MAT_FINAL_ASSEMBLY));
}

inline void add_step(
    Vec unknowns,
    Vec augmented_step,
    double alpha)
{
    PetscInt u0 = 0;
    PetscInt u1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(unknowns, &u0, &u1));
    if (u1 > u0) {
        std::vector<PetscInt> rows(static_cast<std::size_t>(u1 - u0));
        std::vector<PetscScalar> values(rows.size(), 0.0);
        for (PetscInt i = u0; i < u1; ++i) {
            rows[static_cast<std::size_t>(i - u0)] = i;
        }
        FALL_N_PETSC_CHECK(VecGetValues(
            augmented_step,
            static_cast<PetscInt>(rows.size()),
            rows.data(),
            values.data()));
        for (auto& value : values) {
            value *= static_cast<PetscScalar>(alpha);
        }
        FALL_N_PETSC_CHECK(VecSetValues(
            unknowns,
            static_cast<PetscInt>(rows.size()),
            rows.data(),
            values.data(),
            ADD_VALUES));
        FALL_N_PETSC_CHECK(VecAssemblyBegin(unknowns));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(unknowns));
    }
}

[[nodiscard]] inline petsc::OwnedVec make_trial_unknowns(
    Vec current,
    Vec augmented_step,
    double alpha)
{
    auto trial = clone(current);
    add_step(
        trial.get(),
        augmented_step,
        alpha);
    return trial;
}

inline void make_trial(
    Vec current,
    Vec augmented_step,
    double alpha,
    Vec trial)
{
    FALL_N_PETSC_CHECK(VecCopy(current, trial));
    add_step(trial, augmented_step, alpha);
}

[[nodiscard]] inline double read_dlambda(
    Vec augmented_step,
    PetscInt n)
{
    MPI_Comm comm =
        petsc_object_comm(reinterpret_cast<PetscObject>(augmented_step));
    PetscInt r0 = 0;
    PetscInt r1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(augmented_step, &r0, &r1));
    double dlambda = 0.0;
    if (n >= r0 && n < r1) {
        PetscScalar value = 0.0;
        FALL_N_PETSC_CHECK(VecGetValues(augmented_step, 1, &n, &value));
        dlambda = static_cast<double>(value);
    }
    MPI_Allreduce(MPI_IN_PLACE, &dlambda, 1, MPI_DOUBLE, MPI_SUM, comm);
    return dlambda;
}

[[nodiscard]] inline double step_norm(
    Vec augmented_step,
    PetscInt n)
{
    (void)n;
    PetscInt r0 = 0;
    PetscInt r1 = 0;
    FALL_N_PETSC_CHECK(VecGetOwnershipRange(augmented_step, &r0, &r1));
    const PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(augmented_step, &values));
    double local = 0.0;
    for (PetscInt i = r0; i < r1; ++i) {
        const auto value = static_cast<double>(values[i - r0]);
        local += value * value;
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(augmented_step, &values));
    MPI_Comm comm =
        petsc_object_comm(reinterpret_cast<PetscObject>(augmented_step));
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
    return std::sqrt(std::max(global, 0.0));
}

inline void configure_linear_solver(
    KSP ksp,
    Mat augmented,
    const NewtonOptions& settings)
{
    FALL_N_PETSC_CHECK(KSPSetOperators(ksp, augmented, augmented));
    FALL_N_PETSC_CHECK(KSPSetType(ksp, settings.ksp_type.c_str()));
    FALL_N_PETSC_CHECK(KSPSetTolerances(
        ksp,
        settings.ksp_rtol,
        settings.ksp_atol,
        PETSC_DEFAULT,
        settings.ksp_max_iterations));
    PC pc = nullptr;
    FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
    FALL_N_PETSC_CHECK(PCSetType(pc, settings.pc_type.c_str()));
    if (settings.reuse_preconditioner) {
        FALL_N_PETSC_CHECK(KSPSetReusePreconditioner(ksp, PETSC_TRUE));
    }
    FALL_N_PETSC_CHECK(KSPSetFromOptions(ksp));
}

} // namespace detail

template <typename EvaluatorT>
[[nodiscard]] NewtonReport
newton(
    State initial_state,
    EvaluatorT&& evaluator,
    NewtonOptions settings = {})
{
    NewtonReport result{};
    if (!initial_state.u) {
        return result;
    }

    settings.max_iter = std::max(settings.max_iter, 1);
    settings.max_line_search_cutbacks =
        std::max(settings.max_line_search_cutbacks, 0);
    settings.cut_factor =
        std::clamp(settings.cut_factor, 0.05, 0.95);
    settings.min_alpha =
        std::clamp(settings.min_alpha, 1.0e-12, 1.0);
    settings.extra_trials =
        std::max(settings.extra_trials, 0);
    settings.armijo = std::clamp(settings.armijo, 0.0, 0.5);
    settings.best_growth = std::max(
        0.0,
        settings.best_growth);
    settings.ksp_max_iterations = std::max(settings.ksp_max_iterations, 1);

    result.u = detail::clone(initial_state.u);
    result.lambda = initial_state.lambda;
    const PetscInt n = detail::global_size(result.u.get());
    if (n <= 0) {
        result.status = NewtonStatus::invalid_input;
        return result;
    }
    MPI_Comm solve_comm = detail::petsc_object_comm(
        reinterpret_cast<PetscObject>(result.u.get()));
    petsc::OwnedKSP ksp;
    FALL_N_PETSC_CHECK(KSPCreate(solve_comm, ksp.ptr()));
    auto augmented = detail::create_augmented_mat(solve_comm, n);
    auto rhs = detail::create_augmented_vec(solve_comm, n);
    auto step = detail::create_augmented_vec(solve_comm, n);
    auto trial_unknowns = detail::duplicate(result.u.get());
    auto diag_vec = detail::duplicate(result.u.get());
    result.augmented_system_allocations = 4;

    // Levenberg-Marquardt regularization state (iteration-level).  mu is the
    //  CURRENT shift applied to the K block; it escalates on singular/failed
    //  steps and relaxes after clean ones.  escalations counts consecutive
    //  growths (a backstop against an unbounded escalation loop).
    const bool reg_on = settings.start > 0.0;
    double mu = 0.0;
    int escalations = 0;

    for (int iter = 0; iter < settings.max_iter; ++iter) {
        // An iterate outside a material's domain cannot be evaluated: the
        //  solve stops with invalid_evaluation, a failed step for the caller.
        auto evaluated = detail::try_evaluate(
            evaluator,
            State{
                .u = result.u.get(),
                .lambda = result.lambda});
        ++result.num_evals;
        if (!evaluated ||
            !detail::is_valid(*evaluated, n))
        {
            result.status =
                NewtonStatus::invalid_input;
            return result;
        }
        auto& eval = *evaluated;

        const double residual_norm =
            detail::norm2(eval.residual.get());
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

        // LM regularization: shift the K block by mu (capped at a fraction of
        //  ||diag(K)||) before building the augmented system.  mu carries over
        //  from the previous iteration's adaptation.
        double mu_max = 0.0;
        if (reg_on) {
            FALL_N_PETSC_CHECK(MatGetDiagonal(eval.K_T.get(), diag_vec.get()));
            const double diagn = detail::norm2(diag_vec.get());
            mu_max = settings.cap *
                     std::max(diagn, 1.0e-30);
            if (mu <= 0.0) {
                mu = settings.start * std::max(diagn, 1.0e-30);
            }
            mu = std::min(mu, mu_max);
            if (mu > 0.0) {
                FALL_N_PETSC_CHECK(MatShift(eval.K_T.get(),
                                            static_cast<PetscScalar>(mu)));
            }
        }

        FALL_N_PETSC_CHECK(MatZeroEntries(augmented.get()));
        FALL_N_PETSC_CHECK(VecSet(rhs.get(), 0.0));
        FALL_N_PETSC_CHECK(VecSet(step.get(), 0.0));
        detail::assemble_matrix(eval, augmented.get());
        detail::assemble_rhs(eval, rhs.get());

        detail::configure_linear_solver(ksp.get(), augmented.get(), settings);
        FALL_N_PETSC_CHECK(KSPSolve(ksp.get(), rhs.get(), step.get()));
        KSPConvergedReason ksp_reason{KSP_CONVERGED_ITERATING};
        PetscInt ksp_iterations = 0;
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp.get(), &ksp_reason));
        FALL_N_PETSC_CHECK(KSPGetIterationNumber(ksp.get(), &ksp_iterations));
        result.last_reason = ksp_reason;
        result.last_ksp_iterations = static_cast<int>(ksp_iterations);
        result.total_ksp_iterations += static_cast<int>(ksp_iterations);
        if (ksp_reason < 0) {
            // Augmented system singular: if regularizing and mu can still grow,
            //  escalate mu and retry (re-evaluates at the same state next iter).
            if (reg_on && mu < mu_max &&
                escalations < settings.max_raises) {
                mu = std::min(mu * settings.grow, mu_max);
                ++escalations;
                continue;
            }
            result.status =
                NewtonStatus::singular;
            result.num_iter = iter;
            result.residual_norm = residual_norm;
            result.constraint = constraint_abs;
            return result;
        }

        const double dlambda =
            detail::read_dlambda(step.get(), n);
        const double correction_norm =
            detail::step_norm(step.get(), n);

        double alpha = 1.0;
        if (settings.line_search_enabled) {
            // Armijo test on the selected merit. The top block of the bordered
            // system gives K du + r_lambda dlambda = -R and the border row
            // g^T du + c_lambda dlambda = -c, so for ||R||^2 and for
            // ||R||^2 + c^2 the slope along the step is -2 m(0). A trial length
            // a is accepted when m(a) <= (1 - 2 merit_decrease a) m(0). Under
            // the Levenberg-Marquardt shift, -2 m(0) is the slope of the linear
            // model of the shifted system.
            const double old_merit = detail::merit(
                eval,
                settings.merit);
            bool accepted = false;
            bool best_valid = false;
            double best_alpha = alpha;
            double best_merit = std::numeric_limits<double>::infinity();
            const auto try_alpha = [&](double trial_alpha) {
                if (!std::isfinite(trial_alpha) ||
                    trial_alpha < settings.min_alpha ||
                    trial_alpha > 1.0)
                {
                    return false;
                }
                detail::make_trial(
                    result.u.get(),
                    step.get(),
                    trial_alpha,
                    trial_unknowns.get());
                // A trial point outside a material's domain is rejected like
                //  one that does not decrease the merit: the step is cut.
                const auto trial_eval = detail::try_evaluate(
                    evaluator,
                    State{
                        .u = trial_unknowns.get(),
                        .lambda =
                            result.lambda + trial_alpha * dlambda});
                ++result.num_evals;
                if (!trial_eval ||
                    !detail::is_valid(
                        *trial_eval, n))
                {
                    return false;
                }

                const double trial_merit = detail::merit(
                    *trial_eval,
                    settings.merit);
                if (std::isfinite(trial_merit) &&
                    (!best_valid || trial_merit < best_merit))
                {
                    best_valid = true;
                    best_alpha = trial_alpha;
                    best_merit = trial_merit;
                }
                const double target =
                    (1.0 - 2.0 * settings.armijo * trial_alpha) *
                    old_merit;
                if (trial_merit <= target) {
                    alpha = trial_alpha;
                    return true;
                }
                return false;
            };
            for (int cutback = 0;
                 cutback <= settings.max_line_search_cutbacks;
                 ++cutback)
            {
                if (try_alpha(alpha)) {
                    accepted = true;
                    break;
                }
                alpha *= settings.cut_factor;
                if (alpha < settings.min_alpha) {
                    break;
                }
            }
            if (!accepted && settings.extra_trials > 0) {
                const int samples = settings.extra_trials;
                for (int i = samples; i >= 1; --i) {
                    const double trial_alpha =
                        static_cast<double>(i) /
                        static_cast<double>(samples + 1);
                    if (try_alpha(trial_alpha)) {
                        accepted = true;
                        break;
                    }
                }
            }
            if (!accepted && settings.accept_best_line_search_trial &&
                best_valid)
            {
                const double allowed =
                    (1.0 + settings.best_growth) *
                    old_merit;
                if (best_merit <= allowed) {
                    alpha = best_alpha;
                    accepted = true;
                }
            }
            if (!accepted) {
                // Line search could not decrease the merit: if regularizing and
                //  mu can still grow, escalate mu and retry (no step applied).
                if (reg_on && mu < mu_max &&
                    escalations < settings.max_raises) {
                    mu = std::min(mu * settings.grow, mu_max);
                    ++escalations;
                    continue;
                }
                result.status =
                    NewtonStatus::search_failed;
                result.num_iter = iter;
                result.residual_norm = residual_norm;
                result.constraint = constraint_abs;
                result.correction = correction_norm;
                return result;
            }
        }

        detail::add_step(
            result.u.get(),
            step.get(),
            alpha);
        result.lambda += alpha * dlambda;
        // Adapt mu after a successful step: relax on a clean full step, tighten
        //  on a damped one.  Reset the escalation backstop.
        if (reg_on) {
            if (alpha >= 0.999) {
                mu = std::max(0.0, mu * settings.drop);
            } else {
                mu = std::min(mu * settings.grow, mu_max);
            }
            escalations = 0;
        }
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

    const auto final_eval = detail::try_evaluate(
        evaluator,
        State{
            .u = result.u.get(),
            .lambda = result.lambda});
    ++result.num_evals;
    if (final_eval &&
        detail::is_valid(*final_eval, n))
    {
        result.residual_norm = detail::norm2(final_eval->residual.get());
        result.constraint = std::abs(final_eval->constraint);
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

}  // namespace fall_n::solve::bordered

#endif // FALL_N_SRC_ANALYSIS_PETSC_BORDERED_MIXED_CONTROL_NEWTON_HH
