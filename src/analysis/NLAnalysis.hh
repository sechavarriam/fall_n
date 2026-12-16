#ifndef FALL_N_SRC_ANALYSIS_NLANALYSIS_HH
#define FALL_N_SRC_ANALYSIS_NLANALYSIS_HH

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <petscsnes.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/Model.hh>
#include "../petsc/PetscRaii.hh"
#include <fall_n/petsc/check.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/util/parallel_for.hh>
#include "AnalysisRouteAudit.hh"
#include "AnalysisObserver.hh"
#include "IncrementalControl.hh"
#include "NonlinearSolvePolicy.hh"
#include "StepDirector.hh"
#include "SteppableSolver.hh"

// =============================================================================
//  NonlinearAnalysis — PETSc SNES-driven Newton-Raphson solver
// =============================================================================
//
//  Solves the nonlinear equilibrium equation:
//
//      R(u) = f_int(u) − f_ext = 0
//
//  using PETSc's SNES (Scalable Nonlinear Equations Solver).
//
//  SNES handles:
//    - Newton with line-search   (-snes_type newtonls)   [default]
//    - Newton with trust-region  (-snes_type newtontr)
//    - Convergence monitoring    (-snes_monitor -snes_converged_reason)
//    - Jacobian verification     (-snes_test_jacobian)
//    - Finite-difference Jacobian (-snes_fd)   [debugging only]
//
//  This class provides:
//    - FormResidual:  R(u) = f_int(u) − f_ext
//    - FormJacobian:  J(u) = K_t(u)  (tangent stiffness)
//    - Incremental load stepping with convergence checking and
//      automatic bisection on diverged steps
//
//  The constitutive response flows through the Strategy injected in
//  each Material<>:
//    element → material_point → Material<> → Strategy → relation
//
//  CONVERGENCE SAFETY:
//    - solve() and solve_incremental() NEVER commit material state
//      when SNES diverges.  This prevents corrupted internal variables
//      from propagating to subsequent load steps.
//    - solve_incremental() implements automatic bisection: when a load
//      step diverges, the step is split into two half-steps and retried,
//      up to a configurable maximum bisection depth.
//    - Both functions return bool (true = all converged).
//
// =============================================================================

namespace fall_n {

template <typename MaterialPolicy,
          typename KinematicPolicy = kin::SmallStrain,
          std::size_t ndofs = MaterialPolicy::dim,
          typename ElemPolicy = SingleElementPolicy<elem::Continuum<MaterialPolicy, ndofs, KinematicPolicy>>>
class NonlinearAnalysis {
public:
    using analysis_route_tag =
        solve::AnalysisRouteTag<solve::AnalysisRouteKind::nonlinear_incremental_newton>;
    static constexpr solve::AnalysisRouteKind analysis_route_kind =
        solve::AnalysisRouteKind::nonlinear_incremental_newton;
    static constexpr solve::AnalysisRouteAuditScope analysis_route_audit_scope =
        solve::canonical_analysis_route_audit_scope(analysis_route_kind);

private:
    using ModelT = Model<MaterialPolicy, KinematicPolicy, ndofs, ElemPolicy>;
    using ElementT = typename ModelT::element_type;
    static constexpr auto dim = MaterialPolicy::dim;

public:
    using model_type = ModelT;
    using element_type = ElementT;
    using NonlinearSolveProfile = solve::Profile;
    using IncrementPredictorKind = solve::Predictor;
    using IncrementPredictorSettings = solve::PredictorOptions;

private:

    static constexpr bool has_local_kernel =
        requires (ElementT& elem, Vec u_local, const Eigen::VectorXd& u_e) {
            { elem.gather(u_local) } -> std::same_as<Eigen::VectorXd>;
            { elem.internal_force(u_e) } -> std::same_as<Eigen::VectorXd>;
            { elem.K_T(u_e) } -> std::same_as<Eigen::MatrixXd>;
            elem.dofs();
        };

    ModelT* model_{nullptr};
    petsc::OwnedSNES snes_{};

    petsc::OwnedVec u_{};       // Global solution
    petsc::OwnedVec r_{};   // Residual vector
    petsc::OwnedVec f_ext_{};   // External forces (current load level)
    petsc::OwnedMat K_{};       // Jacobian (tangent stiffness)

    bool is_setup_{false};

    // ─── Performance timing ───────────────────────────────────────
    util::Timer timer_;

public:

    // ─── Step callback (optional) ─────────────────────────────────
    //  Invoked after each converged load step in solve_incremental().
    //  Arguments: (step_number, lambda, model_ref)
    struct StepReport {
        double time_start{0.0};
        double time_target{0.0};
        double last_attempt_p_start{0.0};
        double last_attempt_p_target{0.0};
        int num_substeps{0};
        int bisection_depth{0};
        int num_iter{0};
        int num_failures{0};
        int num_attempts{0};
        int last_snes_reason{0};
        double last_function_norm{0.0};
        std::string last_solver_profile_label{};
        std::string last_solver_snes_type{};
        std::string last_solver_linesearch_type{};
        std::string last_solver_ksp_type{};
        std::string last_solver_pc_type{};
        double last_solver_ksp_rtol{PETSC_DETERMINE};
        double last_solver_ksp_atol{PETSC_DETERMINE};
        double last_solver_ksp_dtol{PETSC_DETERMINE};
        int last_solver_ksp_max_iterations{PETSC_DETERMINE};
        int last_solver_ksp_reason{0};
        int last_solver_ksp_iterations{0};
        std::string last_solver_factor_mat_ordering_type{};
        int last_solver_factor_levels{-1};
        bool last_solver_factor_reuse_ordering{false};
        bool last_solver_factor_reuse_fill{false};
        int last_solver_pc_asm_overlap{-1};
        std::string last_solver_pc_asm_type{};
        std::string last_solver_petsc_options_prefix{};
        std::string last_solver_pc_sub_ksp_type{};
        std::string last_solver_pc_sub_pc_type{};
        bool last_solver_ksp_reuse_preconditioner{false};
        int last_solver_snes_lag_preconditioner{0};
        int last_solver_snes_lag_jacobian{0};
        bool converged{false};
        bool by_residual{false};
        double residual_limit{0.0};
    };

    struct StepOptions {
        bool enabled{false};
        double min_dt{0.0};
        double max_dt{0.0};
        double cut_factor{0.5};
        double grow_factor{1.25};
        int max_cuts{8};
        int easy_iter{6};
        int hard_iter{12};
        int easy_steps{2};
    };

private:

    using StepCallback = std::function<void(int, double, const ModelT&)>;
    StepCallback step_callback_{};
    using FailureCallback =
        std::function<void(const ModelT&, const StepReport&)>;
    FailureCallback failure_callback_{};

    // ─── Observer protocol (optional) ─────────────────────────────
    //  Structured alternative to StepCallback, supporting start/step/end
    //  lifecycle events via the AnalysisObserver protocol.
    solve::detail::Callbacks<ModelT> observer_{};

    // ─── Single-step (incremental) state ──────────────────────────
    //  Persisted between begin_incremental() and subsequent step() calls.
    using control_type = std::function<void(double, Vec, Vec, ModelT*)>;
    control_type       apply_fn_{};
    petsc::OwnedVec f_ref_{};
    double        time_{0.0};
    int           step_{0};
    double        dt_{0.0};
    int           max_bisections_{4};
    bool          active_{false};
    bool          commit_rule_{true};
    bool          log_{true};
    StepOptions step_options_{};
    double        dt0_{0.0};
    int           easy_streak_{0};
    solve::StepDirector<ModelT> director_{};
    std::vector<NonlinearSolveProfile> profiles_{};
    IncrementPredictorSettings predictor_{};
    petsc::OwnedVec u_prior_{};
    petsc::OwnedVec du_pred_{};
    petsc::OwnedVec r_pred_{};
    petsc::OwnedVec du_lin_{};
    petsc::OwnedKSP ksp_pred_{};
    double time_prior_{0.0};
    bool has_previous_converged_u_{false};
    StepReport prior_report_{};

public:
    struct Checkpoint {
        typename ModelT::checkpoint_type model{};
        petsc::OwnedVec displacement{};
        petsc::OwnedVec external_force{};
        petsc::OwnedVec prior_displacement{};
        double time{0.0};
        double prior_time{0.0};
        int    num_steps{0};
        double time_step{0.0};
        int    max_bisections{0};
        bool   active{false};
        bool   has_previous_converged_displacement{false};
        StepReport prior_report{};
    };

    using checkpoint_type = Checkpoint;

private:

    // ─── Penalty coupling hooks (optional) ────────────────────────
    //  Called after standard element assembly in FormResidual / FormJacobian
    //  to inject additional coupling terms (e.g. penalty rebar coupling).
    //    residual_hook_(u_local, f_int_local, dm)
    //    jacobian_hook_(u_local, J_mat, dm)
    using ResidualHook = std::function<void(Vec, Vec, DM)>;
    using GlobalResidualHook = std::function<void(Vec, Vec, DM)>;
    using JacobianHook = std::function<void(Vec, Mat, DM)>;
    ResidualHook residual_hook_{};
    GlobalResidualHook global_residual_hook_{};
    JacobianHook jacobian_hook_{};
    StepReport report_{};

    template <typename... Args>
    void trace(const char* format, Args&&... args) const
    {
        if (log_) {
            PetscPrintf(
                PETSC_COMM_WORLD,
                format,
                std::forward<Args>(args)...);
        }
    }

    [[nodiscard]] double min_time_step() const noexcept
    {
        if (!step_options_.enabled) {
            return 0.0;
        }
        if (step_options_.min_dt > 0.0) {
            return step_options_.min_dt;
        }
        const auto bisection_floor =
            std::ldexp(dt0_ > 0.0 ? dt0_ : dt_,
                       -(std::max(max_bisections_, 0) + 3));
        return std::max(bisection_floor, 1.0e-12);
    }

    [[nodiscard]] double max_time_step() const noexcept
    {
        if (!step_options_.enabled) {
            return 1.0;
        }
        if (step_options_.max_dt > 0.0) {
            return step_options_.max_dt;
        }
        return dt0_ > 0.0 ? dt0_ : 1.0;
    }

    [[nodiscard]] double clamp_time_step(double value) const noexcept
    {
        if (!step_options_.enabled) {
            return value;
        }
        return std::clamp(
            value,
            min_time_step(),
            max_time_step());
    }

    void reset_predictor()
    {
        u_prior_ = petsc::OwnedVec{};
        du_pred_ = petsc::OwnedVec{};
        r_pred_ = petsc::OwnedVec{};
        du_lin_ = petsc::OwnedVec{};
        ksp_pred_ = petsc::OwnedKSP{};
        time_prior_ = 0.0;
        has_previous_converged_u_ = false;
        prior_report_ = StepReport{};
    }

    void store_prior(Vec u_previous, double p_previous)
    {
        if (!u_previous) {
            return;
        }
        if (!u_prior_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_previous, u_prior_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(u_previous, u_prior_.get()));
        time_prior_ = p_previous;
        has_previous_converged_u_ = true;
    }

    bool predict_tangent(
        Vec current_state,
        const NonlinearSolveProfile& profile)
    {
        if (!current_state) {
            return false;
        }

        if (!r_pred_) {
            FALL_N_PETSC_CHECK(VecDuplicate(current_state, r_pred_.ptr()));
        }
        if (!du_lin_) {
            FALL_N_PETSC_CHECK(VecDuplicate(current_state, du_lin_.ptr()));
        }
        if (!ksp_pred_) {
            FALL_N_PETSC_CHECK(KSPCreate(PETSC_COMM_WORLD, ksp_pred_.ptr()));
        }

        FALL_N_PETSC_CHECK(VecCopy(current_state, u_));
        FALL_N_PETSC_CHECK(SNESComputeFunction(snes_.get(), u_.get(), r_pred_.get()));

        PetscReal norm = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(r_pred_.get(), NORM_2, &norm));
        // A state outside a material's domain comes back as a SNES domain
        // error, which leaves a residual that is not finite: no predictor.
        if (!(norm > 0.0)
            || !std::isfinite(static_cast<double>(norm))) {
            return false;
        }

        FALL_N_PETSC_CHECK(
            SNESComputeJacobian(snes_.get(), u_.get(), K_.get(), K_.get()));
        fall_n::apply_linear_solver_profile(ksp_pred_.get(), profile);
        FALL_N_PETSC_CHECK(
            KSPSetOperators(ksp_pred_.get(), K_.get(), K_.get()));

        FALL_N_PETSC_CHECK(VecCopy(r_pred_.get(), du_lin_.get()));
        FALL_N_PETSC_CHECK(VecScale(du_lin_.get(), -1.0));
        FALL_N_PETSC_CHECK(VecSet(r_pred_.get(), 0.0));
        FALL_N_PETSC_CHECK(
            KSPSolve(
                ksp_pred_.get(),
                du_lin_.get(),
                r_pred_.get()));

        KSPConvergedReason ksp_reason{KSP_CONVERGED_ITERATING};
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp_pred_.get(), &ksp_reason));
        if (ksp_reason <= 0) {
            FALL_N_PETSC_CHECK(VecCopy(current_state, u_));
            return false;
        }

        PetscReal correction_norm = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(r_pred_.get(), NORM_2, &correction_norm));
        if (!(correction_norm > 0.0)) {
            FALL_N_PETSC_CHECK(VecCopy(current_state, u_));
            return false;
        }

        FALL_N_PETSC_CHECK(VecAXPY(u_, 1.0, r_pred_.get()));
        return true;
    }

    bool predict(Vec current_state,
                                    double p_current,
                                    double p_target,
                                    int bisection_level,
                                    const NonlinearSolveProfile& profile)
    {
        FALL_N_PETSC_CHECK(VecCopy(current_state, u_));

        if (!predictor_.enabled ||
            predictor_.kind == IncrementPredictorKind::none) {
            return false;
        }

        if (predictor_.kind ==
            IncrementPredictorKind::tangent) {
            if (predictor_.skip_bisection &&
                bisection_level > 0) {
                return false;
            }
            return predict_tangent(current_state, profile);
        }

        if (predictor_.kind ==
                IncrementPredictorKind::secant_tangent &&
            !has_previous_converged_u_) {
            if (predictor_.skip_bisection &&
                bisection_level > 0) {
                return false;
            }
            return predict_tangent(current_state, profile);
        }

        if (!has_previous_converged_u_) {
            return false;
        }

        if (predictor_.skip_bisection &&
            bisection_level > 0) {
            return false;
        }

        if (predictor_.kind ==
                IncrementPredictorKind::adaptive_secant &&
            predictor_.skip_cutback &&
            (prior_report_.num_failures > 0 ||
             prior_report_.bisection_depth > 0)) {
            return false;
        }

        const double previous_increment = p_current - time_prior_;
        const double requested_increment = p_target - p_current;
        if (previous_increment <= 1.0e-14 || requested_increment <= 1.0e-14) {
            return false;
        }

        if (predictor_.kind ==
            IncrementPredictorKind::adaptive_secant)
        {
            const auto accepted_substeps = std::max(
                prior_report_.num_substeps,
                1);
            const auto average_newton_iterations =
                static_cast<double>(
                    prior_report_.num_iter) /
                static_cast<double>(accepted_substeps);
            if (average_newton_iterations >
                static_cast<double>(
                    predictor_.hard_iter)) {
                return false;
            }
        }

        double scale = requested_increment / previous_increment;
        scale = std::clamp(
            scale,
            0.0,
            std::max(0.0, predictor_.max_scale));
        scale = std::min(scale, predictor_.max_relative_increment_norm);

        if (!(scale > 0.0)) {
            return false;
        }

        if (!du_pred_) {
            FALL_N_PETSC_CHECK(VecDuplicate(current_state, du_pred_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(current_state, du_pred_.get()));
        FALL_N_PETSC_CHECK(
            VecAXPY(du_pred_.get(), -1.0, u_prior_.get()));

        PetscReal last_increment_norm = 0.0;
        FALL_N_PETSC_CHECK(
            VecNorm(du_pred_.get(), NORM_2, &last_increment_norm));
        if (!(last_increment_norm > 0.0)) {
            return false;
        }

        FALL_N_PETSC_CHECK(VecAXPY(u_, scale, du_pred_.get()));
        return true;
    }

    void adapt_time_step(
        double final_substep_size,
        bool used_cutback)
    {
        if (!step_options_.enabled) {
            return;
        }

        const auto accepted_substeps = std::max(
            report_.num_substeps,
            1);
        const auto average_newton_iterations =
            static_cast<double>(
                report_.num_iter) /
            static_cast<double>(accepted_substeps);

        if (used_cutback ||
            report_.bisection_depth > 0 ||
            average_newton_iterations >=
                static_cast<double>(
                    step_options_.hard_iter)) {
            dt_ = clamp_time_step(final_substep_size);
            easy_streak_ = 0;
            return;
        }

        if (average_newton_iterations <=
            static_cast<double>(
                step_options_.easy_iter)) {
            ++easy_streak_;
            if (easy_streak_ >=
                std::max(step_options_.easy_steps, 1)) {
                dt_ = clamp_time_step(
                    std::max(dt_, final_substep_size) *
                    step_options_.grow_factor);
                easy_streak_ = 0;
                return;
            }
        } else {
            easy_streak_ = 0;
        }

        dt_ = clamp_time_step(std::max(dt_, final_substep_size));
    }

    [[nodiscard]] const std::vector<NonlinearSolveProfile>&
    active_profiles() const noexcept
    {
        return solve::detail::active_profiles(profiles_);
    }

    void apply_solve_profile_(const NonlinearSolveProfile& profile)
    {
        fall_n::apply_nonlinear_solve_profile(snes_.get(), profile);
    }

    void record_attempt(
        const NonlinearSolveProfile& profile,
        SNESConvergedReason reason,
        double norm,
        const solve::Acceptance& acceptance)
    {
        auto& diag = report_;
        diag.num_attempts += 1;
        diag.last_solver_profile_label = profile.label;
        diag.last_solver_snes_type = profile.resolved_snes_type();
        diag.last_solver_linesearch_type = profile.resolved_line_search();
        diag.last_solver_ksp_type = profile.ksp_type;
        diag.last_solver_pc_type = profile.pc_type;
        diag.last_solver_ksp_rtol = profile.linear_tuning.rtol;
        diag.last_solver_ksp_atol = profile.linear_tuning.atol;
        diag.last_solver_ksp_dtol = profile.linear_tuning.dtol;
        diag.last_solver_ksp_max_iterations =
            profile.linear_tuning.max_iter;
        KSP ksp{nullptr};
        FALL_N_PETSC_CHECK(SNESGetKSP(snes_.get(), &ksp));
        KSPConvergedReason ksp_reason{KSP_CONVERGED_ITERATING};
        PetscInt ksp_iterations{0};
        if (ksp != nullptr) {
            FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp, &ksp_reason));
            FALL_N_PETSC_CHECK(KSPGetIterationNumber(ksp, &ksp_iterations));
        }
        diag.last_solver_ksp_reason = static_cast<int>(ksp_reason);
        diag.last_solver_ksp_iterations = static_cast<int>(ksp_iterations);
        diag.last_solver_factor_mat_ordering_type =
            profile.linear_tuning.ordering;
        diag.last_solver_factor_levels = profile.linear_tuning.levels;
        diag.last_solver_factor_reuse_ordering =
            profile.linear_tuning.reuse_ordering;
        diag.last_solver_factor_reuse_fill =
            profile.linear_tuning.reuse_fill;
        diag.last_solver_pc_asm_overlap =
            profile.linear_tuning.overlap;
        diag.last_solver_pc_asm_type =
            profile.linear_tuning.pc_asm_type_enabled
                ? std::string{
                      solve::detail::asm_type_label(profile.linear_tuning.asm_type)}
                : std::string{};
        diag.last_solver_petsc_options_prefix =
            profile.linear_tuning.prefix;
        diag.last_solver_pc_sub_ksp_type =
            profile.linear_tuning.pc_sub_ksp_type;
        diag.last_solver_pc_sub_pc_type =
            profile.linear_tuning.pc_sub_pc_type;
        diag.last_solver_ksp_reuse_preconditioner =
            profile.linear_tuning.reuse_pc;
        diag.last_solver_snes_lag_preconditioner =
            profile.linear_tuning.lag_pc;
        diag.last_solver_snes_lag_jacobian =
            profile.linear_tuning.lag_jacobian;
        diag.last_snes_reason = static_cast<int>(reason);
        diag.last_function_norm = norm;
        diag.by_residual =
            acceptance.by_residual;
        diag.residual_limit =
            acceptance.residual_limit;
    }

    // ─── SNES callback context ────────────────────────────────────

    struct Context {
        ModelT* model;
        Vec     f_ext;
        ResidualHook* residual_hook;
        GlobalResidualHook* global_residual_hook;
        JacobianHook* jacobian_hook;

        // Reusable scratch buffers for the local-vector assembly fast path
        // (FormResidual / FormJacobian). Resized lazily on first use; capacity
        // is preserved across SNES iterations to avoid heap thrash in the
        // Newton hot path.
        std::vector<Eigen::VectorXd> u_e{};
        std::vector<Eigen::VectorXd> f_e{};
        std::vector<Eigen::MatrixXd> K_e{};
    } ctx_{};

    // ─── SNES callback: Residual  R(u) = f_int(u) − f_ext ────────
    //
    //  Called by SNES at each Newton iteration to evaluate the residual.
    //  Internal forces f_int are assembled element-by-element, where
    //  each element evaluates σ(ε) through the material's Strategy.
    //
    //  Assembly is parallelised in two phases:
    //    Phase 1 — Extract element DOFs + compute f_e  (parallel, thread-safe)
    //    Phase 2 — Inject f_e into PETSc local vector  (sequential, PETSc API)
    //
    //  A trial state outside a material's domain (fall_n::DomainError) is
    //  reported to SNES as a domain error, so the line search shortens the
    //  step. Called directly with snes == nullptr (evaluate_residual_at), the
    //  DomainError reaches the caller.

    static PetscErrorCode FormResidual(
        SNES snes, Vec u_global, Vec R_out, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, [&] {
            assemble_residual_(static_cast<Context*>(ctx_ptr), u_global, R_out);
        });
        PetscFunctionReturn(status);
    }

    static void assemble_residual_(Context* ctx, Vec u_global, Vec R_out)
    {
        auto* model = ctx->model;
        DM    dm    = model->dm();

        // Scatter global → local (+ add imposed BCs). The local vectors go
        // back to the DM also when a material update throws.
        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, u_global, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model->prescribed()));

        petsc::DMLocalVector f_int_local_lease{dm};
        Vec f_int_local = f_int_local_lease;
        FALL_N_PETSC_CHECK(VecSet(f_int_local, 0.0));

        if constexpr (has_local_kernel) {
            const auto num_elems = model->elements().size();

            // Reuse persistent scratch buffers (capacity preserved across calls)
            auto& elem_dofs = ctx->u_e;
            auto& elem_f    = ctx->f_e;
            elem_dofs.resize(num_elems);
            elem_f   .resize(num_elems);

            for (std::size_t e = 0; e < num_elems; ++e) {
                elem_dofs[e] = model->elements()[e].gather(u_local);
            }

            util::parallel_for(num_elems, [&](std::size_t e) {
                elem_f[e] = model->elements()[e].internal_force(elem_dofs[e]);
            });

            for (std::size_t e = 0; e < num_elems; ++e) {
                const auto& dofs = model->elements()[e].dofs();
                FALL_N_PETSC_CHECK(VecSetValues(
                    f_int_local, static_cast<PetscInt>(dofs.size()),
                    dofs.data(), elem_f[e].data(), ADD_VALUES));
            }
        } else {
            // Generic path for structural type-erased elements: assemble through
            // the FiniteElement interface without assuming access to local DOF
            // extraction or explicit local stiffness vectors.
            for (auto& element : model->elements()) {
                element.add_internal_force(u_local, f_int_local);
            }
        }

          // Penalty coupling hook (e.g. embedded rebar)
          if (ctx->residual_hook && *ctx->residual_hook)
              (*ctx->residual_hook)(u_local, f_int_local, dm);

          // Scatter local f_int → global residual
          FALL_N_PETSC_CHECK(VecSet(R_out, 0.0));
          FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, f_int_local, ADD_VALUES, R_out));

          // Global residual hook for contributions whose constrained scatter
          // is better represented directly in the reduced algebraic space.
          if (ctx->global_residual_hook && *ctx->global_residual_hook)
              (*ctx->global_residual_hook)(u_local, R_out, dm);

          // The global hook injects ADD_VALUES directly into the reduced
          // algebraic vector, so it must be explicitly assembled before PETSc
          // can interpret the residual consistently inside SNES.
          FALL_N_PETSC_CHECK(VecAssemblyBegin(R_out));
          FALL_N_PETSC_CHECK(VecAssemblyEnd(R_out));

          // R = f_int − f_ext
          FALL_N_PETSC_CHECK(VecAXPY(R_out, -1.0, ctx->f_ext));
    }

    // ─── SNES callback: Jacobian  J(u) = K_t(u) ──────────────────
    //
    //  Called by SNES to assemble the tangent stiffness matrix.
    //  Each element evaluates C_t(ε) through the material's Strategy:
    //    - ElasticUpdate: C_t = C_e (constant)
    //    - InelasticUpdate: C_t = C_ep (algorithmic consistent tangent)
    //
    //  Assembly is parallelised in two phases:
    //    Phase 1 — Extract DOFs + compute K_e  (parallel, thread-safe)
    //    Phase 2 — Inject K_e into PETSc Mat   (sequential, PETSc API)
    //
    //  A fall_n::DomainError is reported as a SNES Jacobian domain error, as
    //  for the residual.

    static PetscErrorCode FormJacobian(
        SNES snes, Vec u_global, Mat J_mat, Mat P_mat, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, J_mat, P_mat, [&] {
            assemble_jacobian_(static_cast<Context*>(ctx_ptr), u_global, J_mat);
        });
        PetscFunctionReturn(status);
    }

    static void assemble_jacobian_(Context* ctx, Vec u_global, Mat J_mat)
    {
        auto* model = ctx->model;
        DM    dm    = model->dm();

        FALL_N_PETSC_CHECK(MatZeroEntries(J_mat));

        // Scatter global → local (+ imposed BCs)
        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, u_global, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model->prescribed()));

        if constexpr (has_local_kernel) {
            const auto num_elems = model->elements().size();

            // Reuse persistent scratch buffers (capacity preserved across calls)
            auto& elem_dofs = ctx->u_e;
            auto& elem_K    = ctx->K_e;
            elem_dofs.resize(num_elems);
            elem_K   .resize(num_elems);

            for (std::size_t e = 0; e < num_elems; ++e) {
                elem_dofs[e] = model->elements()[e].gather(u_local);
            }

            util::parallel_for(num_elems, [&](std::size_t e) {
                elem_K[e] = model->elements()[e].K_T(elem_dofs[e]);
            });

            for (std::size_t e = 0; e < num_elems; ++e) {
                const auto& dofs = model->elements()[e].dofs();
                FALL_N_PETSC_CHECK(petsc::add_matrix(J_mat, dofs, elem_K[e]));
            }
        } else {
            for (auto& element : model->elements()) {
                element.add_K_T(u_local, J_mat);
            }
        }

        // Penalty coupling hook (e.g. embedded rebar)
        if (ctx->jacobian_hook && *ctx->jacobian_hook)
            (*ctx->jacobian_hook)(u_local, J_mat, dm);

        FALL_N_PETSC_CHECK(MatAssemblyBegin(J_mat, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(J_mat, MAT_FINAL_ASSEMBLY));
    }

    // ─── Commit material state after global convergence ─────────

    void sync_model() {
        DM dm = model_->dm();

        Vec u_local;
        DMGetLocalVector(dm, &u_local);
        VecSet(u_local, 0.0);
        DMGlobalToLocal(dm, u_, INSERT_VALUES, u_local);
        VecAXPY(u_local, 1.0, model_->prescribed());

        VecSet(model_->displacement(), 0.0);
        VecCopy(u_local, model_->displacement());

        DMRestoreLocalVector(dm, &u_local);
    }

    void commit_materials() {
        DM dm = model_->dm();

        Vec u_local;
        DMGetLocalVector(dm, &u_local);
        VecSet(u_local, 0.0);
        DMGlobalToLocal(dm, u_, INSERT_VALUES, u_local);
        VecAXPY(u_local, 1.0, model_->prescribed());

        for (auto& element : model_->elements()) {
            element.commit(u_local);
        }

        VecSet(model_->displacement(), 0.0);
        VecCopy(u_local, model_->displacement());
        DMRestoreLocalVector(dm, &u_local);
    }

    // ─── Revert material state after diverged step ───────────────
    //
    //  Explicitly reverts all element material states to the last
    //  committed values.  Called when the bisection engine detects
    //  SNES divergence.  This is a safety measure: constitutive
    //  evaluations during failed Newton iterations may leave
    //  trial-state buffers in an inconsistent state; revert
    //  guarantees a clean slate for the next attempt.

    void revert_materials() {
        for (auto& element : model_->elements()) {
            element.revert();
        }
    }

public:

    auto model() const { return model_; }
    void set_commit_rule(bool enabled) { commit_rule_ = enabled; }
    [[nodiscard]] bool commit_rule() const noexcept { return commit_rule_; }

    void commit() {
        commit_materials();
        model_->update_strains();
    }

    [[nodiscard]] checkpoint_type checkpoint() const {
        checkpoint_type checkpoint;

        if (u_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_.get(),
                                            checkpoint.displacement.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(u_.get(),
                                       checkpoint.displacement.get()));
        }

        if (f_ext_) {
            FALL_N_PETSC_CHECK(VecDuplicate(f_ext_.get(),
                                            checkpoint.external_force.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(f_ext_.get(),
                                       checkpoint.external_force.get()));
        }
        if (has_previous_converged_u_ && u_prior_) {
            FALL_N_PETSC_CHECK(VecDuplicate(
                u_prior_.get(),
                checkpoint.prior_displacement.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(
                u_prior_.get(),
                checkpoint.prior_displacement.get()));
        }

        checkpoint.model = model_->checkpoint();
        checkpoint.time = time_;
        checkpoint.prior_time = time_prior_;
        checkpoint.num_steps = step_;
        checkpoint.time_step = dt_;
        checkpoint.max_bisections = max_bisections_;
        checkpoint.active = active_;
        checkpoint.has_previous_converged_displacement =
            has_previous_converged_u_;
        checkpoint.prior_report =
            prior_report_;
        return checkpoint;
    }

    void restore(const checkpoint_type& checkpoint) {
        setup();
        revert_materials();

        if (checkpoint.displacement && u_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.displacement.get(), u_.get()));
        }

        if (checkpoint.external_force && f_ext_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.external_force.get(),
                                       f_ext_.get()));
        }

        ctx_.f_ext = f_ext_;
        time_ = checkpoint.time;
        time_prior_ = checkpoint.prior_time;
        step_ = checkpoint.num_steps;
        dt_ = checkpoint.time_step;
        max_bisections_ = checkpoint.max_bisections;
        active_ = checkpoint.active;
        has_previous_converged_u_ =
            checkpoint.has_previous_converged_displacement;
        prior_report_ =
            checkpoint.prior_report;
        u_prior_ = petsc::OwnedVec{};
        if (checkpoint.prior_displacement) {
            FALL_N_PETSC_CHECK(VecDuplicate(
                checkpoint.prior_displacement.get(),
                u_prior_.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(
                checkpoint.prior_displacement.get(),
                u_prior_.get()));
        }
        model_->restore(checkpoint.model);
    }

    /// Register a callback invoked after each converged load step.
    /// Signature: void(int step, double lambda, const ModelT& model).
    void set_step_callback(StepCallback cb) { step_callback_ = std::move(cb); }
    void set_failure_callback(FailureCallback cb) {
        failure_callback_ = std::move(cb);
    }

    /// Register penalty coupling hooks called after standard element assembly.
    void set_residual_hook(ResidualHook hook) { residual_hook_ = std::move(hook); }
    void set_global_hook(GlobalResidualHook hook) {
        global_residual_hook_ = std::move(hook);
    }
    void set_jacobian_hook(JacobianHook hook) { jacobian_hook_ = std::move(hook); }

    /// Register a structured observer (start/step/end lifecycle).
    /// Accepts any observer-like object (CompositeObserver, DynamicObserverList, etc.)
    template <typename Obs>
    void set_observer(Obs& obs) {
        observer_ = solve::detail::make_callbacks<ModelT>(obs);
    }

    /// Register an ObserverCallback directly.
    void set_observer(solve::detail::Callbacks<ModelT> cb) {
        observer_ = std::move(cb);
    }

    /// Raw SNES handle (non-owning). Exposed for tests that inspect the
    /// solver object itself, for example its communicator.
    SNES snes() const noexcept { return snes_.get(); }

    /// Query SNES convergence reason after solve (positive = converged).
    SNESConvergedReason converged_reason() const {
        SNESConvergedReason reason;
        SNESGetConvergedReason(snes_, &reason);
        return reason;
    }

    /// Number of SNES iterations from the last solve.
    PetscInt num_iter() const {
        PetscInt its;
        SNESGetIterationNumber(snes_, &its);
        return its;
    }

    /// Euclidean norm of the last SNES residual vector, when available.
    double residual_norm() const {
        if (!snes_ || !r_) {
            return 0.0;
        }
        PetscReal norm = 0.0;
        Vec residual = nullptr;
        SNESGetFunction(snes_, &residual, nullptr, nullptr);
        if (!residual) {
            residual = r_.get();
        }
        if (residual) {
            VecNorm(residual, NORM_2, &norm);
        }
        return static_cast<double>(norm);
    }

    /// Borrowed view of the current global unknown vector.
    ///
    /// This is a solver-extension seam: second-generation continuation
    /// policies can seed their own algebra from the exact vector that SNES
    /// would otherwise update. The returned handle is non-owning and remains
    /// valid only while this analysis object owns its PETSc storage.
    [[nodiscard]] Vec solution()
    {
        setup();
        return u_.get();
    }

    /// Borrowed view of the current external-force vector in global algebra.
    [[nodiscard]] Vec external_force()
    {
        setup();
        return f_ext_.get();
    }

    /// Borrowed view of the reusable tangent matrix used by SNES.
    [[nodiscard]] Mat K_T()
    {
        setup();
        return K_.get();
    }

    /// Clone the current global unknown vector.
    [[nodiscard]] petsc::OwnedVec copy_solution()
    {
        setup();
        petsc::OwnedVec out;
        FALL_N_PETSC_CHECK(VecDuplicate(u_.get(), out.ptr()));
        FALL_N_PETSC_CHECK(VecCopy(u_.get(), out.get()));
        return out;
    }

    /// Allocate a global vector compatible with the SNES residual/unknowns.
    [[nodiscard]] petsc::OwnedVec make_vector()
    {
        setup();
        petsc::OwnedVec out;
        FALL_N_PETSC_CHECK(VecDuplicate(u_.get(), out.ptr()));
        FALL_N_PETSC_CHECK(VecSet(out.get(), 0.0));
        return out;
    }

    /// Allocate a tangent matrix compatible with the active DMPlex layout.
    [[nodiscard]] petsc::OwnedMat make_K_T()
    {
        setup();
        petsc::OwnedMat out;
        FALL_N_PETSC_CHECK(DMCreateMatrix(model_->dm(), out.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(
            out.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        return out;
    }

    /// Replace the current global unknown vector without committing material
    /// state. This is useful when an external continuation kernel accepts a
    /// correction and wants the standard analysis/model state to observe it.
    void set_solution(Vec source)
    {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(source, u_.get()));
        sync_model();
    }

    /// Apply the stored incremental control law at a trial parameter value
    /// without advancing p_done_ or committing constitutive history.
    ///
    /// The control law is the same absolute law installed by
    /// begin_incremental(...). For the XFEM reduced-column benchmark this means
    /// the top-face Dirichlet drift and axial force split are evaluated exactly
    /// as in the SNES path. This method deliberately does not call SNESSolve().
    void apply_control(double p)
    {
        setup();
        if (!active_ || !apply_fn_ || !f_ref_) {
            throw std::logic_error(
                "NonlinearAnalysis::apply_incremental_control_parameter "
                "requires begin_incremental(...) first");
        }
        apply_fn_(p, f_ref_, f_ext_, model_);
        ctx_.f_ext = f_ext_;
    }

    /// Evaluate R(u, p) with the same assembly path used by PETSc SNES.
    ///
    /// The caller controls the current load/control parameter through
    /// apply_incremental_control_parameter(...). No material state is committed
    /// here; callers implementing trial continuation should checkpoint/rollback
    /// around rejected states just as solve_incremental() does internally.
    /// A trial state outside a material's domain throws fall_n::DomainError;
    /// the continuation engines treat it as a failed step.
    void assemble_residual(Vec u_global, Vec residual_out)
    {
        setup();
        FALL_N_PETSC_CHECK(
            FormResidual(nullptr, u_global, residual_out, &ctx_));
    }

    /// Evaluate K_t(u, p) with the same tangent assembly path used by SNES.
    /// Throws fall_n::DomainError as evaluate_residual_at() does.
    void assemble_K_T(Vec u_global, Mat tangent_out)
    {
        setup();
        FALL_N_PETSC_CHECK(
            FormJacobian(nullptr, u_global, tangent_out, tangent_out, &ctx_));
    }

    /// Expose rollback of non-committed trial material buffers to external
    /// continuation drivers. This mirrors the safety step used after failed
    /// SNES attempts.
    void revert()
    {
        revert_materials();
    }

    /// Accept a solution produced by an external nonlinear kernel.
    ///
    /// This is the commit seam used by bordered/mixed-control solvers that
    /// reuse NonlinearAnalysis assembly but do not call SNESSolve(). The caller
    /// is responsible for having applied the corresponding incremental control
    /// parameter before acceptance.
    void accept(
        Vec accepted_solution,
        double accepted_p,
        StepReport diagnostics = {})
    {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(accepted_solution, u_.get()));
        sync_model();
        if (commit_rule_) {
            commit_materials();
        }
        time_ = accepted_p;
        ++step_;
        diagnostics.time_target = accepted_p;
        diagnostics.last_attempt_p_target = accepted_p;
        diagnostics.num_substeps =
            std::max(diagnostics.num_substeps, 1);
        diagnostics.converged = true;
        report_ = diagnostics;
        prior_report_ = diagnostics;
        model_->update_strains();
        notify_step();
    }

    // ─── Setup (call before solve, or called automatically) ──────

    void setup() {
        if (is_setup_) return;

        DM dm = model_->dm();

        FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, u_.ptr()));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, r_.ptr()));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, f_ext_.ptr()));
        FALL_N_PETSC_CHECK(DMCreateMatrix(dm, K_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(K_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));

        VecSet(u_, 0.0);
        VecSet(r_, 0.0);

        // Assemble global external forces
        VecSet(f_ext_, 0.0);
        DMLocalToGlobal(dm, model_->loads(), ADD_VALUES, f_ext_);

          ctx_ = {model_, f_ext_, &residual_hook_, &global_residual_hook_, &jacobian_hook_};

        SNESSetFunction(snes_, r_, FormResidual, &ctx_);
        SNESSetJacobian(snes_, K_, K_, FormJacobian, &ctx_);

        is_setup_ = true;
    }

    // ─── Single load step solve ─────────────────────────────────
    //
    //  Solves the nonlinear equilibrium R(u) = f_int(u) - f_ext = 0
    //  in a single step from u = 0.
    //
    //  Returns:
    //    true  — SNES converged; material state committed, model updated.
    //    false — SNES diverged; u is left at the SNES output but material
    //            state is NOT committed (prevents corruption).
    //
    //  After calling solve(), you can always query converged_reason()
    //  and num_iterations() for diagnostics.

    [[nodiscard]] const StepReport&
    report() const noexcept
    {
        return report_;
    }

    void set_profiles(std::vector<NonlinearSolveProfile> profiles)
    {
        profiles_ = std::move(profiles);
    }

    [[nodiscard]] const std::vector<NonlinearSolveProfile>&
    profiles() const noexcept
    {
        return profiles_;
    }

    void set_predictor(IncrementPredictorSettings settings)
    {
        predictor_ = settings;
    }

    [[nodiscard]] const IncrementPredictorSettings&
    predictor() const noexcept
    {
        return predictor_;
    }

    /// Access the performance timer (read timing data after solve).
    const util::Timer& timer() const { return timer_; }
          util::Timer& timer()       { return timer_; }

    bool solve() {
        timer_.start("setup");
        setup();
        timer_.stop("setup");

        report_ = StepReport{};
        VecSet(u_, 0.0);

        timer_.start("solve");
        SNESConvergedReason reason{SNES_CONVERGED_ITERATING};
        double norm = 0.0;
        solve::Acceptance acceptance{};
        for (const auto& profile : active_profiles()) {
            apply_solve_profile_(profile);
            FALL_N_PETSC_CHECK(SNESSolve(snes_, nullptr, u_));
            FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes_, &reason));
            norm = residual_norm();
            acceptance =
                fall_n::assess_nonlinear_solve_attempt(
                    profile, reason, norm);
            record_attempt(
                profile, reason, norm, acceptance);
            if (acceptance.accepted) {
                break;
            }
        }
        timer_.stop("solve");

        if (acceptance.accepted) {
            // Converged — safe to commit
            timer_.start("commit");
            if (commit_rule_)
                commit_materials();
            else
                sync_model();
            timer_.stop("commit");
            report_.converged = true;
            if (acceptance.by_residual) {
                trace(
                    "  NonlinearAnalysis::solve() accepted small-residual "
                    "policy (reason=%d, ||F||=%.6e <= %.6e)\n",
                    static_cast<int>(reason),
                    norm,
                    acceptance.residual_limit);
            }
            model_->update_strains();
            return true;
        }

        // Diverged — revert material state and do NOT commit
        revert_materials();
        trace(
            "  *** NonlinearAnalysis::solve() DIVERGED (reason=%d) ***\n",
            static_cast<int>(reason));
        model_->update_strains();  // update for post-processing (u may be garbage)
        return false;
    }

    // ─── Incremental stepping with automatic bisection ─────────
    //
    //  Advances the control parameter p from 0 to 1 in N equal steps.
    //  The actual system state at each step is determined by the
    //  injected IncrementalControlPolicy (default: LoadControl).
    //
    //    step k:  p = k/N      k = 1, ..., N
    //             scheme.apply(p, f_full, f_ext, model)
    //
    //  At each step, SNES solves R(u) = f_int(u) - f_ext = 0 with the
    //  previous converged u as the initial guess.
    //
    //  AUTOMATIC BISECTION (adaptive step-cutting):
    //    When a step [p_prev → p_target] diverges, the algorithm:
    //      1. Reverts u to the last converged state.
    //      2. Restores the scheme to p_prev (absolute apply).
    //      3. Splits the step into two half-steps:
    //            [p_prev → p_mid]  then  [p_mid → p_target]
    //      4. Retries each half, recursively up to max_bisections levels.
    //
    //  Returns:
    //    true  — all steps converged (possibly after bisection).
    //    false — at least one step failed even after max bisections.
    //
    //  Usage:
    //    nl.solve_incremental(10);                     // LoadControl (default)
    //    nl.solve_incremental(20, 4, LoadControl{});   // explicit
    //    nl.solve_incremental(20, 4, DisplacementControl{42, 0, 0.01});
    //    nl.solve_incremental(10, 4, make_control(my_lambda));

    /// Backward-compatible overload (pure load control).
    bool solve_incremental(int num_steps, int max_bisections = 4) {
        return solve_incremental(num_steps, max_bisections, solve::LoadControl{});
    }

    /// Incremental solve with injectable control scheme.
    ///
    /// The control parameter p advances from 0 to 1 in num_steps equal
    /// increments.  At each sub-step, scheme.apply(p, f_full, f_ext, model)
    /// sets the system state (external forces, imposed displacements, etc.).
    ///
    /// CS must satisfy IncrementalControlPolicy<CS, ModelT>.
    template <typename CS>
    bool solve_incremental(int num_steps, int max_bisections, CS scheme) {
        static_assert(solve::Control<CS, ModelT>,
            "CS must satisfy IncrementalControlPolicy<CS, ModelT>");

        begin_incremental(num_steps, max_bisections, std::move(scheme));
        bool all_ok = true;

        trace(
            "  Incremental solve: %d steps, max bisection depth = %d\n",
            num_steps, max_bisections);

        if (observer_.on_start) observer_.on_start(*model_);

        for (int step = 1; step <= num_steps; ++step) {
            const double p_target = static_cast<double>(step) / num_steps;

            trace(
                "\n  ── Step %d/%d: p = %.4f → %.4f ──\n",
                step, num_steps, time_, p_target);

            report_ = StepReport{
                .time_start = time_,
                .time_target = p_target,
            };

            if (!advance_to(p_target)) {
                all_ok = false;
                trace(
                    "\n  *** ABORT at step %d/%d (p=%.4f) — "
                    "bisection exhausted after %d levels ***\n",
                    step, num_steps, p_target, max_bisections);
                break;
            }
        }

        trace(
            "  Incremental solve %s at p = %.4f\n",
            all_ok ? "COMPLETED" : "ABORTED", time_);

        if (observer_.on_end) observer_.on_end(*model_);

        return all_ok;
    }

private:

    // ─── Bisection engine (type-erased, single engine) ──────────
    //
    //  Attempts to advance the solution from p_current to p_target
    //  using the stored apply_fn_ and f_full_ members (set by
    //  begin_incremental). Both solve_incremental() and the single-step
    //  API go through this one engine.
    //
    //  Algorithm:
    //    1. Snapshot u.
    //    2. apply_fn_(p_target, ...) → set system state, SNESSolve
    //       through the profile cascade.
    //    3. Converged → commit, record diagnostics, return true.
    //    4. Diverged → revert u, revert material, apply_fn_(p_current).
    //       Bisect: p_mid = (p_current + p_target) / 2, recurse.
    //    5. budget == 0 → give up, return false.
    //
    //  The scheme's apply() is ABSOLUTE: no save/restore is needed
    //  in the scheme itself — only p determines the system state.

    bool bisect_step(double p_current, double p_target,
                            int bisections_left,
                            int bisection_level = 0)
    {
        report_.last_attempt_p_start = p_current;
        report_.last_attempt_p_target = p_target;

        petsc::OwnedVec U_snap{};
        VecDuplicate(u_, U_snap.ptr());
        VecCopy(u_, U_snap);

        SNESConvergedReason reason{SNES_CONVERGED_ITERATING};
        PetscInt its{0};
        double norm = 0.0;

        for (const auto& profile : active_profiles()) {
            revert_materials();
            apply_fn_(p_target, f_ref_, f_ext_, model_);
            ctx_.f_ext = f_ext_;
            const bool used_predictor = predict(
                U_snap.get(), p_current, p_target, bisection_level, profile);
            apply_solve_profile_(profile);

            trace(
                "    trying solver profile '%s' at p=%.6f (%s guess)\n",
                profile.label.c_str(),
                p_target,
                used_predictor ? "predicted" : "current-state");

            FALL_N_PETSC_CHECK(SNESSolve(snes_, nullptr, u_));

            FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes_, &reason));
            FALL_N_PETSC_CHECK(SNESGetIterationNumber(snes_, &its));
            norm = residual_norm();
            const auto acceptance =
                fall_n::assess_nonlinear_solve_attempt(
                    profile, reason, norm);
            record_attempt(
                profile, reason, norm, acceptance);
            report_.bisection_depth =
                std::max(report_.bisection_depth,
                         bisection_level);

            if (acceptance.accepted) {
                if (commit_rule_)
                    commit_materials();
                else
                    sync_model();
                store_prior(U_snap.get(), p_current);
                report_.num_substeps += 1;
                report_.num_iter +=
                    static_cast<int>(its);
                report_.converged = true;
                trace(
                    "    p=%.6f  converged  (profile=%s, reason=%d, %d iterations%s)\n",
                    p_target,
                    profile.label.c_str(),
                    static_cast<int>(reason),
                    static_cast<int>(its),
                    acceptance.by_residual
                        ? ", accepted-by-small-residual-policy"
                        : "");
                return true;
            }
        }

        // Capture the failed trial state before rollback so validation audits
        // can inspect the exact section/fiber configuration that exhausted
        // the current continuation slice.
        sync_model();
        if (failure_callback_) {
            failure_callback_(*model_, report_);
        }

        VecCopy(U_snap, u_);
        revert_materials();

        apply_fn_(p_current, f_ref_, f_ext_, model_);
        ctx_.f_ext = f_ext_;
        sync_model();

        trace(
            "    p=%.6f  DIVERGED   (profile=%s, reason=%d, %d iterations)\n",
            p_target,
            report_.last_solver_profile_label.c_str(),
            static_cast<int>(reason),
            static_cast<int>(its));
        report_.num_failures += 1;
        report_.converged = false;

        if (bisections_left <= 0) {
            trace(
                "    No bisection budget remaining at p=%.6f.\n",
                p_target);
            return false;
        }

        double p_mid = 0.5 * (p_current + p_target);

        trace(
            "    Bisecting: p = %.6f → %.6f → %.6f  "
            "(depth remaining: %d)\n",
            p_current, p_mid, p_target,
            bisections_left - 1);

        if (!bisect_step(p_current, p_mid,
                                bisections_left - 1,
                                bisection_level + 1))
            return false;

        if (!bisect_step(p_mid, p_target,
                                bisections_left - 1,
                                bisection_level + 1))
            return false;

        return true;
    }

    void notify_step()
    {
        if (commit_rule_ && step_callback_) {
            step_callback_(step_, time_, *model_);
        }
        if (commit_rule_ && observer_.on_step) {
            solve::StepEvent ev{
                static_cast<PetscInt>(step_),
                time_,
                u_.get(),
                nullptr};
            observer_.on_step(ev, *model_);
        }
    }

    bool advance_to(double requested_target)
    {
        constexpr double tol = 1.0e-14;

        const double outer_target = std::clamp(requested_target, time_, 1.0);
        if (outer_target <= time_ + tol) {
            return false;
        }

        const auto outer_checkpoint = checkpoint();
        double local_increment = outer_target - time_;
        if (step_options_.enabled) {
            local_increment = std::min(
                clamp_time_step(std::max(dt_, min_time_step())),
                local_increment);
        }

        bool used_cutback = false;
        int cutbacks_used = 0;

        while (time_ < outer_target - tol) {
            local_increment = std::min(local_increment, outer_target - time_);
            const double p_subtarget = time_ + local_increment;

            if (bisect_step(time_, p_subtarget, max_bisections_, 0)) {
                time_ = p_subtarget;
                continue;
            }

            if (!step_options_.enabled ||
                cutbacks_used >= step_options_.max_cuts) {
                restore(outer_checkpoint);
                report_.converged = false;
                model_->update_strains();
                return false;
            }

            const double next_increment =
                clamp_time_step(
                    local_increment * step_options_.cut_factor);
            if (next_increment >= local_increment - tol ||
                next_increment < min_time_step() - tol) {
                restore(outer_checkpoint);
                report_.converged = false;
                model_->update_strains();
                return false;
            }

            used_cutback = true;
            ++cutbacks_used;
            trace(
                "    Requested-step cutback: Δp = %.6f → %.6f  "
                "(remaining to target: %.6f, cutback %d/%d)\n",
                local_increment,
                next_increment,
                outer_target - time_,
                cutbacks_used,
                step_options_.max_cuts);
            local_increment = next_increment;
        }

        ++step_;
        adapt_time_step(local_increment, used_cutback);
        prior_report_ = report_;
        notify_step();
        model_->update_strains();
        return true;
    }

public:

    // =================================================================
    //  Single-Step API (incremental)
    // =================================================================

    /// Initialize the incremental stepping state.
    ///
    /// Must be called before step() / step_to() / step_n().
    /// Sets up the SNES solver, zeroes the solution, captures the
    /// reference force vector, and stores the control scheme.
    ///
    /// After begin_incremental(), call step() or step_to(p) to advance.
    void begin_incremental(int num_steps, int max_bisections = 4) {
        begin_incremental(num_steps, max_bisections, solve::LoadControl{});
    }

    /// Initialize incremental stepping with an injectable control scheme.
    template <typename CS>
    void begin_incremental(int num_steps, int max_bisections, CS scheme) {
        static_assert(solve::Control<CS, ModelT>,
            "CS must satisfy IncrementalControlPolicy<CS, ModelT>");

        setup();
        VecSet(u_, 0.0);

        // Capture reference force at p = 1.0
        f_ref_ = petsc::OwnedVec{};
        VecDuplicate(f_ext_, f_ref_.ptr());
        VecCopy(f_ext_, f_ref_);

        dt_              = 1.0 / num_steps;
        dt0_      = dt_;
        max_bisections_  = max_bisections;
        time_          = 0.0;
        step_      = 0;
        easy_streak_ = 0;
        report_ = StepReport{};
        reset_predictor();

        // Type-erase the scheme into a std::function
        apply_fn_ = [s = std::move(scheme)](
            double p, Vec ff, Vec fe, ModelT* m) mutable {
            s.apply(p, ff, fe, m);
        };

        active_ = true;

        trace(
            "  begin_incremental: %d steps (dp=%.6f), "
            "max bisection depth = %d\n",
            num_steps, dt_, max_bisections_);
    }

    /// Advance exactly one load increment.
    ///
    /// Requires a prior call to begin_incremental().
    /// Returns true if the step converged (possibly after bisection).
    bool step() {
        assert(active_ &&
            "call begin_incremental() before step()");

        if (time_ >= 1.0 - 1.0e-14) {
            return false;
        }

        const double p_target = std::min(time_ + dt_, 1.0);

        trace(
            "\n  ── Step %d: p = %.4f → %.4f ──\n",
            step_ + 1, time_, p_target);

        report_ = StepReport{
            .time_start = time_,
            .time_target = p_target,
        };

        return advance_to(p_target);
    }

    /// Advance until p >= p_target, respecting the StepDirector.
    ///
    /// Returns the StepVerdict that caused the loop to exit:
    ///   - Continue — reached p_target normally
    ///   - Pause    — a director condition fired before p_target
    ///   - Stop     — divergence or director requested termination
    solve::StepVerdict step_to(double p_target) {
        return step_to(p_target, director_);
    }

    /// Advance until p >= p_target with an explicit director.
    solve::StepVerdict step_to(double p_target,
                                const solve::StepDirector<ModelT>& director)
    {
        assert(active_ &&
            "call begin_incremental() before step_to()");

        while (time_ < p_target - 1e-14) {
            const double step_target =
                std::min(time_ + std::max(dt_, 0.0), p_target);

            report_ = StepReport{
                .time_start = time_,
                .time_target = step_target,
            };

            if (!advance_to(step_target)) {
                return solve::StepVerdict::stop;
            }

            if (director) {
                solve::StepEvent ev{
                    static_cast<PetscInt>(step_),
                    time_,
                    u_,
                    nullptr   // no velocity in static analysis
                };
                auto verdict = director(ev, *model_);
                if (verdict != solve::StepVerdict::proceed) {
                    return verdict;
                }
            }
        }
        return solve::StepVerdict::proceed;
    }

    /// Advance exactly n load increments, respecting the StepDirector.
    solve::StepVerdict step_n(int n) {
        return step_n(n, director_);
    }

    /// Advance exactly n load increments with an explicit director.
    solve::StepVerdict step_n(int n,
                               const solve::StepDirector<ModelT>& director)
    {
        assert(active_ &&
            "call begin_incremental() before step_n()");

        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }

            if (director) {
                solve::StepEvent ev{
                    static_cast<PetscInt>(step_),
                    time_,
                    u_,
                    nullptr
                };
                auto verdict = director(ev, *model_);
                if (verdict != solve::StepVerdict::proceed) {
                    return verdict;
                }
            }
        }
        return solve::StepVerdict::proceed;
    }


    // =================================================================
    //  Accessors for SteppableSolver concept
    // =================================================================

    /// Current control parameter (0 = unloaded, 1 = full load).
    double time() const { return time_; }

    /// Current step count since begin_incremental().
    PetscInt num_steps() const { return static_cast<PetscInt>(step_); }


    // =================================================================
    //  Runtime reconfiguration
    // =================================================================

    /// Set a persistent StepDirector for step_to() / step_n() calls.
    void set_director(solve::StepDirector<ModelT> dir) {
        director_ = std::move(dir);
    }

    /// Get the current increment size dp.
    double time_step() const { return dt_; }

    /// Change the increment size at runtime.
    void set_time_step(double dp) { dt_ = dp; }

    void set_step_options(StepOptions settings)
    {
        step_options_ = std::move(settings);
    }

    [[nodiscard]] const StepOptions&
    step_options() const noexcept
    {
        return step_options_;
    }

    /// Enable or silence the incremental-step trace emitted by this solver.
    ///
    /// This only affects the solver's own progress messages; higher-level
    /// observers and validation summaries remain under their own control.
    void set_log(bool enabled) noexcept
    {
        log_ = enabled;
    }


    // =================================================================
    //  State transfer
    // =================================================================

    /// Get a snapshot of the current analysis state.
    /// The returned Vecs are borrowed — valid only while this object lives.
    solve::Handoff handoff() const {
        return solve::Handoff{
            .displacement = u_,
            .velocity     = nullptr,
            .time         = time_,
            .step         = static_cast<PetscInt>(step_)
        };
    }


    // ─── Constructor / Destructor ─────────────────────────────────

    explicit NonlinearAnalysis(ModelT* model) : model_{model} {
        FALL_N_PETSC_CHECK(SNESCreate(PETSC_COMM_WORLD, snes_.ptr()));
        FALL_N_PETSC_CHECK(SNESSetFromOptions(snes_.get()));
        FALL_N_PETSC_CHECK(SNESSetDM(snes_.get(), model_->dm()));
    }

    NonlinearAnalysis() = default;

    ~NonlinearAnalysis() = default;

    // Neither copyable nor movable.  setup() hands SNES the address of ctx_
    // as the context of FormResidual/FormJacobian, and ctx_ points at the
    // hook members of this object.  A moved analysis would leave SNES with
    // the address of the source.  Build it in place from the model.
    NonlinearAnalysis(const NonlinearAnalysis&)            = delete;
    NonlinearAnalysis& operator=(const NonlinearAnalysis&) = delete;
    NonlinearAnalysis(NonlinearAnalysis&&)                 = delete;
    NonlinearAnalysis& operator=(NonlinearAnalysis&&)      = delete;
};


} // namespace fall_n

#endif // FALL_N_SRC_ANALYSIS_NLANALYSIS_HH
