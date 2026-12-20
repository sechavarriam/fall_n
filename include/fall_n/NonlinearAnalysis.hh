#pragma once

/// \file
/// fall_n::NonlinearAnalysis, the nonlinear static analysis of a Model: it solves
/// R(u) = f_int(u) − f_ext = 0 with a PETSc SNES, in one step or in increments of a control
/// parameter p ∈ [0, 1], with bisection, adaptive increments, predictors and a list of solver
/// profiles, and records each step in a StepReport [PETScUsersManual2026],
/// [Crisfield1991_NLFEA_Vol1].

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <concepts>
#include <petscsnes.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/Model.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/util/Log.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/util/parallel_for.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/Steps.hh>

namespace fall_n {

/// Nonlinear static analysis of a Model, solved with a PETSc SNES.
///
/// Equilibrium. The unknown u holds the free degrees of freedom (a global vector of the DM);
/// the local field that the elements see adds the prescribed values. The analysis solves
///
///     R(u) = f_int(u) − f_ext = 0 ,   with the Jacobian K_T(u) = ∂R/∂u ,
///
/// both assembled element by element [Crisfield1991_NLFEA_Vol1]. Each element computes its
/// internal force from the stress σ of its material points and its tangent K_T,e from the
/// material tangent D, which an inelastic law gives as its algorithmic consistent tangent
/// [SimoTaylor1985_ConsistentTangent]. Optional hooks add coupling terms to R and K_T (the
/// penalty ties of embedded bars, for one).
///
/// Solver profiles. Before each SNES attempt the analysis writes a solve::Profile into its
/// SNES; the default is Newton with backtracking line search and a direct LU solve. An
/// attempt is accepted when SNES converges, or when the solve::ResidualAcceptance rule of the
/// profile admits it; otherwise the next profile of the list is tried, in the incremental
/// path from the same start.
///
/// PETSc options. The constructor reads the PETSc options database once (SNESSetFromOptions).
/// The first profile of the list is the primary: before each of its attempts the analysis
/// writes it and then applies the options database on top of it
/// (solve::detail::apply_user_options), so an option given on the command line, in
/// PETSC_OPTIONS or in a .petscrc file (-snes_type, -snes_rtol, -ksp_type, -pc_type,
/// -snes_linesearch_type, ...) wins over the primary profile. The later profiles are the
/// fallbacks: each is written without the options on top, so a fallback attempt runs the
/// method of its profile. A fallback resets what fall_n::apply_nonlinear_solve_profile
/// writes: the SNES type, the SNES tolerances (atol, rtol, stol and the iteration cap; the
/// evaluation cap when the profile gives one), the divergence tolerance, the KSP options
/// prefix, type and four tolerances, the PC type, the line-search type when the profile
/// names one, and the factorization, ASM, lag and reuse settings that the profile sets.
/// Everything else survives from the attempts before: monitors and viewers, the line-search
/// parameters, the settings of the method and of the PC that no profile field covers, and
/// every field that the profile leaves at its "leave" value. The tangent predictor follows
/// the same rule on its own KSP, whose options prefix is solve::predictor_options_prefix
/// followed by the prefix of the profile.
///
/// Use. solve() takes the whole load in one step from u = 0. The incremental path
/// (begin_incremental, then step, step_to or step_n; or solve_incremental) advances p from 0
/// to 1 through a control law that models solve::Control (load control by default) and sets
/// f_ext and the prescribed values for each p. A sub-increment whose profiles all fail is
/// bisected up to max_bisections levels; with solve::AdaptiveSteps, a requested step is also cut
/// back; a requested step that still fails is undone as a whole. Continuation kernels outside
/// SNES (regularized Newton, energy minimization, bordered Newton) reuse the assembly through
/// apply_control, assemble_residual, assemble_K_T, revert and accept.
///
/// Material history. With commit_rule() true, an accepted step commits the material state of
/// every element. With false, it only copies the solution into the model, leaves the trial
/// state, and the caller commits it with commit(). Every attempt of the incremental path
/// starts by reverting the trial state to the committed one, so no trial state of a failed
/// attempt survives.
///
/// Known limitations. An attempt that the small-residual rule accepts is committed and
/// reported as converged although SNES reported divergence (StepReport::by_residual tells it
/// apart). accept() commits the state an external kernel hands it and reports it as converged
/// without checking its residual; see accept().
///
/// The analysis is built in place from a reference to the model, keeps its address, and is
/// neither default-constructible, copyable nor movable. The model must outlive it (not
/// checked). The template argument deduces from the model:
///
/// \code
/// NonlinearAnalysis nl{model};  // NonlinearAnalysis<decltype(model)>
/// \endcode
///
/// \tparam ModelType  model that the analysis solves, a Model; its element type, space,
///                    dimension and DOF count fix the analysis
template <typename ModelType>
class NonlinearAnalysis {
private:
    /// Spatial dimension of the model, ModelType::dim.
    static constexpr auto dim = ModelType::dim;

public:
    /// Model type that the analysis solves, ModelType.
    using model_type = ModelType;
    /// Element type stored by the model.
    using element_type = typename ModelType::element_type;
    /// Solver profile type, solve::Profile.
    using NonlinearSolveProfile = solve::Profile;
    /// Predictor kind, solve::Predictor.
    using IncrementPredictorKind = solve::Predictor;
    /// Predictor settings, solve::PredictorOptions.
    using IncrementPredictorSettings = solve::PredictorOptions;

private:

    /// True when the element type offers the local kernel of the parallel assembly,
    /// elem::LocalKernel.
    ///
    /// The kernel is gather(u_local), which gives u_e, internal_force(u_e), which gives f_e,
    /// K_T(u_e), which gives K_e, and dofs(), the global indices. The assembly then evaluates
    /// the elements in parallel (util::parallel_for); otherwise it calls add_internal_force
    /// and add_K_T of each element, one after the other.
    static constexpr bool has_local_kernel = elem::LocalKernel<element_type>;

    ModelType* model_;          ///< model being solved; not owned, never null
    petsc::OwnedSNES snes_{};   ///< nonlinear solver, created by the constructor

    petsc::OwnedVec u_{};       ///< unknown u on the free degrees of freedom [L] (rotations [rad])
    petsc::OwnedVec r_{};       ///< residual R that SNES evaluates into, in the units of R
    petsc::OwnedVec f_ext_{};   ///< external force f_ext at the current p [F] (moments [F·L])
    /// Global tangent stiffness K_T; SNES uses it as Jacobian and as preconditioning matrix.
    petsc::OwnedMat K_{};

    /// setup() has created the vectors, the matrix and the SNES callbacks.
    bool is_setup_{false};

    /// Wall-clock time of the stages "setup", "solve" and "commit" of solve().
    util::Timer timer_;

public:

    /// Record of one requested step, of solve() or of accept().
    ///
    /// It holds the interval, the work the step took, and the settings and outcome of its
    /// last attempt.
    ///
    /// step(), step_to() and solve_incremental() reset it at the start of every requested step,
    /// solve() at its start, and accept() replaces it. After each attempt the SNES, line-search,
    /// KSP and PC types, the SNES tolerances and the KSP reason and iteration count are read
    /// back from PETSc, so they show what ran, the PETSc options included; the other
    /// last_solver_* fields copy the profile of the last attempt.
    struct StepReport {
        double time_start{0.0};            ///< p at the start of the requested step [-]
        double time_target{0.0};           ///< p requested for the step [-]
        double last_attempt_p_start{0.0};  ///< start of the interval of the last attempt [-]
        double last_attempt_p_target{0.0}; ///< end of the interval of the last attempt [-]
        int num_substeps{0};      ///< accepted sub-increments (bisection halves, cut pieces)
        int bisection_depth{0};   ///< deepest bisection level of any attempt; 0 without bisection
        int num_iter{0};          ///< SNES iterations summed over the accepted sub-increments
        int num_failures{0};      ///< sub-increments on which every profile failed
        int num_attempts{0};      ///< profile attempts, accepted or not
        int last_snes_reason{0};  ///< SNESConvergedReason of the last attempt
        double last_function_norm{0.0}; ///< ‖R‖₂ at the end of the last attempt, units of R
        std::string last_solver_profile_label{};   ///< Profile::label of the last attempt
        std::string last_solver_snes_type{};       ///< SNES type of the last attempt (SNESGetType)
        /// Line-search type that the SNES of the last attempt holds (SNESLineSearchGetType).
        ///
        /// A method without a line search, such as the trust region, holds one that it does
        /// not use; empty when PETSc gives no type.
        std::string last_solver_linesearch_type{};
        std::string last_solver_ksp_type{};        ///< KSP type of the last attempt (KSPGetType)
        std::string last_solver_pc_type{};         ///< PC type of the last attempt (PCGetType)
        /// SNES absolute residual tolerance of the last attempt, in the units of R
        /// (SNESGetTolerances).
        double last_solver_snes_atol{0.0};
        /// SNES relative residual tolerance of the last attempt [-].
        double last_solver_snes_rtol{0.0};
        /// SNES relative step tolerance on ‖Δu‖₂ / ‖u‖₂ of the last attempt [-].
        double last_solver_snes_stol{0.0};
        int last_solver_snes_max_iterations{0};  ///< SNES iteration cap of the last attempt
        /// SNES cap on residual evaluations of the last attempt.
        int last_solver_snes_max_function_evaluations{0};
        /// KSP relative tolerance of the profile [-]; PETSC_DETERMINE: the PETSc default.
        double last_solver_ksp_rtol{PETSC_DETERMINE};
        /// KSP absolute tolerance of the profile; PETSC_DETERMINE: the PETSc default.
        double last_solver_ksp_atol{PETSC_DETERMINE};
        /// KSP divergence tolerance of the profile [-]; PETSC_DETERMINE: the PETSc default.
        double last_solver_ksp_dtol{PETSC_DETERMINE};
        /// KSP iteration cap of the profile; PETSC_DETERMINE: the PETSc default.
        int last_solver_ksp_max_iterations{PETSC_DETERMINE};
        /// KSPConvergedReason of the last linear solve of the last attempt.
        int last_solver_ksp_reason{0};
        /// Iterations of the last linear solve of the last attempt.
        int last_solver_ksp_iterations{0};
        /// Factorization ordering of the profile; empty: the PETSc choice.
        std::string last_solver_factor_mat_ordering_type{};
        int last_solver_factor_levels{-1};          ///< ILU/ICC fill levels; -1: the PETSc choice
        bool last_solver_factor_reuse_ordering{false}; ///< profile reuses the ordering
        bool last_solver_factor_reuse_fill{false};     ///< profile reuses the fill ratio
        int last_solver_pc_asm_overlap{-1};          ///< ASM overlap; -1: the PETSc choice
        /// Label of the ASM variant when the profile writes one; empty otherwise.
        std::string last_solver_pc_asm_type{};
        std::string last_solver_petsc_options_prefix{}; ///< options prefix of the KSP
        std::string last_solver_pc_sub_ksp_type{};   ///< KSP type of the ASM subdomains
        std::string last_solver_pc_sub_pc_type{};    ///< PC type of the ASM subdomains
        bool last_solver_ksp_reuse_preconditioner{false}; ///< profile reuses the preconditioner
        int last_solver_snes_lag_preconditioner{0};  ///< preconditioner lag; 0: the PETSc setting
        int last_solver_snes_lag_jacobian{0};        ///< Jacobian lag; 0: the PETSc setting
        /// The step reached its target, also by small-residual acceptance or by accept().
        bool converged{false};
        /// The last attempt was accepted by the small-residual rule (earlier ones not recorded).
        bool by_residual{false};
        /// Limit on ‖R‖₂ that accepted the last attempt, units of R; 0 unless by_residual.
        double residual_limit{0.0};
    };

private:

    /// Step callback: (number of steps taken, p, model), after every accepted requested step.
    using StepCallback = std::function<void(int, double, const ModelType&)>;
    StepCallback step_callback_{};   ///< step callback; empty for none
    /// Failure callback, run when every profile failed on a sub-increment.
    ///
    /// Arguments: the model holding the failed iterate and the report so far.
    using FailureCallback =
        std::function<void(const ModelType&, const StepReport&)>;
    FailureCallback failure_callback_{};  ///< failure callback; empty for none

    /// Observer callbacks; each of on_start, on_step and on_end may be empty.
    ///
    /// on_start and on_end run around solve_incremental, on_step after every accepted step.
    solve::detail::Callbacks<ModelType> observer_{};

    /// Type-erased control law (p, f_ref, f_ext, model).
    ///
    /// It sets f_ext and the prescribed values of the model for the control parameter p.
    using control_type = std::function<void(double, Vec, Vec, ModelType*)>;
    control_type       apply_fn_{};   ///< control law of begin_incremental; empty before
    /// Reference external force f_ref [F] (moments [F·L]), copied by begin_incremental.
    petsc::OwnedVec f_ref_{};
    double        time_{0.0};          ///< control parameter p reached [-]
    int           step_{0};            ///< steps taken since begin_incremental
    double        dt_{0.0};            ///< increment Δp of the next requested step [-]
    int           max_bisections_{4};  ///< bisection levels allowed per sub-increment
    bool          active_{false};      ///< begin_incremental has run
    /// true: accepted steps commit the material state; false: they only update the model.
    bool          commit_rule_{true};
    bool          log_{true};          ///< emit the step trace through util::Log
    /// Adaptive increment of the requested steps; empty, the default, for none.
    std::optional<solve::AdaptiveSteps> step_options_{};
    double        dt0_{0.0};           ///< increment set by begin_incremental, Δp₀ [-]
    int           easy_streak_{0};     ///< easy steps in a row
    /// Persistent director of step_to and step_n; empty for none.
    solve::StepDirector<ModelType> director_{};
    /// Profiles in the order they are tried; empty selects the default list.
    std::vector<NonlinearSolveProfile> profiles_{};
    IncrementPredictorSettings predictor_{};  ///< predictor settings
    /// u_prior: the solution at the start of the last accepted sub-increment.
    petsc::OwnedVec u_prior_{};
    petsc::OwnedVec du_pred_{};  ///< work vector of the secant predictor, u_n − u_prior
    /// Work vector of the tangent predictor: R(u_n), then the solution Δu.
    petsc::OwnedVec r_pred_{};
    /// Work vector of the tangent predictor: the right-hand side −R(u_n).
    petsc::OwnedVec du_lin_{};
    /// KSP of the tangent predictor, configured with the profile of the attempt; its options
    /// prefix is that of the analysis, then solve::predictor_options_prefix, then the prefix
    /// of the profile.
    petsc::OwnedKSP ksp_pred_{};
    double time_prior_{0.0};     ///< p_prior, the control parameter of u_prior [-]
    bool has_previous_converged_u_{false};  ///< u_prior holds an accepted state
    /// Report of the previous requested step, read by the adaptive-secant predictor.
    StepReport prior_report_{};

public:
    /// Copy of the state of the analysis and its model, for checkpoint() and restore().
    ///
    /// Every member is an owned copy. It does not hold the configuration (profiles,
    /// predictor, step options, commit rule, callbacks, hooks, director), the control law and
    /// f_ref, the initial increment Δp₀ or the easy-step streak: restore() leaves those as
    /// they are.
    struct Checkpoint {
        /// Model::checkpoint: displacement, prescribed values, loads, elements and materials.
        typename ModelType::checkpoint_type model{};
        petsc::OwnedVec displacement{};       ///< copy of u; empty before setup()
        petsc::OwnedVec external_force{};     ///< copy of f_ext; empty before setup()
        /// Copy of u_prior; empty without secant history.
        petsc::OwnedVec prior_displacement{};
        double time{0.0};          ///< control parameter p reached [-]
        double prior_time{0.0};    ///< p of prior_displacement [-]
        int    num_steps{0};       ///< steps taken since begin_incremental
        double time_step{0.0};     ///< increment Δp of the next requested step [-]
        int    max_bisections{0};  ///< bisection levels allowed per sub-increment
        bool   active{false};      ///< begin_incremental had run
        /// prior_displacement holds an accepted state.
        bool   has_previous_converged_displacement{false};
        StepReport prior_report{}; ///< report of the previous requested step
    };

    /// Checkpoint type of the solve::Checkpointable concept.
    using checkpoint_type = Checkpoint;

private:

    /// Residual hook (u_local, f_int_local, dm), which adds coupling forces to f_int.
    ///
    /// It adds into the local internal-force vector after the elements and before the
    /// scatter to the global residual.
    using ResidualHook = std::function<void(Vec, Vec, DM)>;
    /// Global residual hook (u_local, R, dm), which adds terms to the global residual.
    ///
    /// It adds with ADD_VALUES, after the scatter and before f_ext is subtracted, for terms
    /// whose scatter through the constraints is simpler on the free degrees of freedom. No
    /// tangent hook matches it; the Jacobian hook adds its stiffness when there is one.
    using GlobalResidualHook = std::function<void(Vec, Vec, DM)>;
    /// Jacobian hook (u_local, K_T, dm), which adds coupling stiffness before the assembly.
    using JacobianHook = std::function<void(Vec, Mat, DM)>;
    ResidualHook residual_hook_{};              ///< residual hook; empty for none
    GlobalResidualHook global_residual_hook_{}; ///< global residual hook; empty for none
    JacobianHook jacobian_hook_{};              ///< Jacobian hook; empty for none
    StepReport report_{};                       ///< report of the current or last step

    /// Logs a message of the step trace under the source "NonlinearAnalysis".
    ///
    /// The message passes when the trace of this analysis is on (set_log) and util::enabled
    /// holds for its level; the arguments are formatted only then.
    ///
    /// \param level  level of the message
    /// \param fmt    format string of std::format, checked at compile time
    /// \param args   values to format
    template <typename... Args>
    void trace(util::Level level, std::format_string<Args...> fmt, Args&&... args) const
    {
        if (log_ && util::enabled(level)) {
            util::log(level, "NonlinearAnalysis",
                      std::format(fmt, std::forward<Args>(args)...));
        }
    }

    /// Smallest increment Δp [-] of the adaptive increment.
    ///
    /// 0 without an adaptive increment; its min_dt when given; otherwise
    /// Δp₀ · 2^−(max_bisections+3), three halvings finer than bisection alone reaches, and at
    /// least 1e-12.
    [[nodiscard]] double min_time_step() const noexcept
    {
        if (!step_options_) {
            return 0.0;
        }
        if (step_options_->min_dt) {
            return *step_options_->min_dt;
        }
        const auto bisection_floor =
            std::ldexp(dt0_ > 0.0 ? dt0_ : dt_,
                       -(std::max(max_bisections_, 0) + 3));
        return std::max(bisection_floor, 1.0e-12);
    }

    /// Largest increment Δp [-] of the adaptive increment.
    ///
    /// 1 without an adaptive increment; its max_dt when given; otherwise Δp₀, or 1 before
    /// begin_incremental.
    [[nodiscard]] double max_time_step() const noexcept
    {
        if (!step_options_) {
            return 1.0;
        }
        if (step_options_->max_dt) {
            return *step_options_->max_dt;
        }
        return dt0_ > 0.0 ? dt0_ : 1.0;
    }

    /// Clamps an increment to [min_time_step(), max_time_step()] with an adaptive increment.
    ///
    /// Without one it returns the value unchanged.
    ///
    /// \pre min_time_step() ≤ max_time_step(), for std::clamp (not checked)
    [[nodiscard]] double clamp_time_step(double value) const noexcept
    {
        if (!step_options_) {
            return value;
        }
        return std::clamp(
            value,
            min_time_step(),
            max_time_step());
    }

    /// Forgets the predictor history and releases the predictor work vectors and KSP.
    ///
    /// The secant history and the previous report are cleared.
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

    /// Stores the start of an accepted sub-increment as the secant history (u_prior, p_prior).
    ///
    /// \param u_previous  solution at the start of the sub-increment; nothing happens when null
    /// \param p_previous  its control parameter [-]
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

    /// Tangent predictor: u = u_n + Δu with K_T(u_n) Δu = −R(u_n), R at the current f_ext.
    ///
    /// The residual and the tangent are evaluated through the SNES callbacks, so the hooks act
    /// and the materials see u_n as a trial state; the linear solve uses the linear part of
    /// the profile on a KSP of its own, under the options prefix of the analysis, then
    /// solve::predictor_options_prefix, then the prefix of the profile. With the primary
    /// profile the PETSc options with that prefix are applied on top
    /// (solve::detail::apply_user_options).
    ///
    /// \param current_state  u_n; nothing happens when null
    /// \param profile        profile whose linear solver is used
    /// \param primary        profile is the first of the list
    /// \return true when u holds the prediction; false, with u = u_n, when R is zero or not
    ///         finite (a domain error), the KSP diverged or Δu is zero
    bool predict_tangent(
        Vec current_state,
        const NonlinearSolveProfile& profile,
        bool primary)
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
        const char* snes_prefix{nullptr};
        FALL_N_PETSC_CHECK(SNESGetOptionsPrefix(snes_.get(), &snes_prefix));
        const std::string predictor_prefix =
            std::string{snes_prefix != nullptr ? snes_prefix : ""} +
            std::string{solve::predictor_options_prefix};
        solve::detail::write_linear_solver_profile(
            ksp_pred_.get(), profile, predictor_prefix);
        if (primary) {
            solve::detail::apply_user_options(ksp_pred_.get());
        }
        FALL_N_PETSC_CHECK(
            KSPSetOperators(ksp_pred_.get(), K_.get(), K_.get()));

        // du_lin_ = −R(u_n) is the right-hand side; the solution Δu goes into r_pred_.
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

    /// Sets the initial guess u of an attempt over [p_current, p_target].
    ///
    /// The guess is u_n or the prediction that predictor() selects (solve::Predictor).
    ///
    /// The secant prediction is u = u_n + s (u_n − u_prior) with
    /// s = min(clamp((p_target − p_n)/(p_n − p_prior), 0, max_scale), max_relative_increment_norm)
    /// [Crisfield1991_NLFEA_Vol1]. No prediction is made when the predictor is off or none;
    /// inside a bisection level with skip_bisection; for the secant kinds without secant
    /// history (secant_tangent then uses the tangent); for adaptive_secant after a step that
    /// had a failure or a bisection (skip_cutback) or more than hard_iter iterations per
    /// accepted sub-increment; when either increment of p is at most 1e-14; or when s or
    /// ‖u_n − u_prior‖ is zero.
    ///
    /// \param current_state    u_n, the solution at the start of the attempt
    /// \param p_current        p_n [-]
    /// \param p_target         end of the interval of the attempt [-]
    /// \param bisection_level  bisection level of the attempt; 0 for a whole sub-increment
    /// \param profile          profile of the attempt, for the linear solve of the tangent
    /// \param primary          profile is the first of the list
    /// \return true when u holds a prediction, false when u = u_n
    bool predict(Vec current_state,
                                    double p_current,
                                    double p_target,
                                    int bisection_level,
                                    const NonlinearSolveProfile& profile,
                                    bool primary)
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
            return predict_tangent(current_state, profile, primary);
        }

        if (predictor_.kind ==
                IncrementPredictorKind::secant_tangent &&
            !has_previous_converged_u_) {
            if (predictor_.skip_bisection &&
                bisection_level > 0) {
                return false;
            }
            return predict_tangent(current_state, profile, primary);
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

    /// Sets Δp for the next requested step from the work of the one just accepted.
    ///
    /// Only with an adaptive increment. The iterations per sub-increment are
    /// num_iter / max(num_substeps, 1) of report(). A hard step (a cutback, a bisection, or at
    /// least hard_iter iterations) sets Δp to the clamped size of its last sub-increment and
    /// resets the streak. An easy step (at most easy_iter iterations) extends the streak; when
    /// the streak reaches easy_steps, Δp becomes max(Δp, last) · grow_factor and the streak
    /// restarts. Otherwise Δp becomes max(Δp, last). The result is always clamped.
    ///
    /// \param final_substep_size  size of the last accepted sub-increment [-]; it can be the
    ///                            remainder up to the target, shorter than Δp
    /// \param used_cutback        the step needed a cutback
    void adapt_time_step(
        double final_substep_size,
        bool used_cutback)
    {
        if (!step_options_) {
            return;
        }
        const solve::AdaptiveSteps& adaptive = *step_options_;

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
                    adaptive.hard_iter)) {
            dt_ = clamp_time_step(final_substep_size);
            easy_streak_ = 0;
            return;
        }

        if (average_newton_iterations <=
            static_cast<double>(
                adaptive.easy_iter)) {
            ++easy_streak_;
            if (easy_streak_ >=
                std::max(adaptive.easy_steps, 1)) {
                dt_ = clamp_time_step(
                    std::max(dt_, final_substep_size) *
                    adaptive.grow_factor);
                easy_streak_ = 0;
                return;
            }
        } else {
            easy_streak_ = 0;
        }

        dt_ = clamp_time_step(std::max(dt_, final_substep_size));
    }

    /// Profiles to try: profiles_, or the default list when it is empty.
    [[nodiscard]] const std::vector<NonlinearSolveProfile>&
    active_profiles() const noexcept
    {
        return solve::detail::active_profiles(profiles_);
    }

    /// Writes a profile into the SNES (fall_n::apply_nonlinear_solve_profile) and, when it is
    /// the primary, the PETSc options on top of it (solve::detail::apply_user_options).
    ///
    /// \param profile  profile of the attempt
    /// \param primary  profile is the first of the list; a fallback gets no options on top
    void apply_solve_profile_(const NonlinearSolveProfile& profile, bool primary)
    {
        fall_n::apply_nonlinear_solve_profile(snes_.get(), profile);
        if (primary) {
            solve::detail::apply_user_options(snes_.get());
        }
    }

    /// Records one attempt in report_.
    ///
    /// It counts the attempt; reads the SNES, line-search, KSP and PC types, the SNES
    /// tolerances and the reason and iterations of the last KSP solve back from PETSc; and
    /// copies the label and the other settings of its profile, the SNES reason, ‖R‖₂ and the
    /// verdict.
    ///
    /// \param profile     profile of the attempt
    /// \param reason      SNES reason at the end of the attempt
    /// \param norm        ‖R‖₂ at the end of the attempt, units of R
    /// \param acceptance  verdict of assess_nonlinear_solve_attempt
    void record_attempt(
        const NonlinearSolveProfile& profile,
        SNESConvergedReason reason,
        double norm,
        const solve::Acceptance& acceptance)
    {
        // A type that PETSc has not set reads as an empty string.
        const auto name = [](const char* type) {
            return type != nullptr ? std::string{type} : std::string{};
        };
        auto& diag = report_;
        diag.num_attempts += 1;
        diag.last_solver_profile_label = profile.label;

        SNESType snes_type{nullptr};
        FALL_N_PETSC_CHECK(SNESGetType(snes_.get(), &snes_type));
        diag.last_solver_snes_type = name(snes_type);
        SNESLineSearch line_search{nullptr};
        FALL_N_PETSC_CHECK(SNESGetLineSearch(snes_.get(), &line_search));
        SNESLineSearchType line_search_type{nullptr};
        FALL_N_PETSC_CHECK(SNESLineSearchGetType(line_search, &line_search_type));
        diag.last_solver_linesearch_type = name(line_search_type);
        PetscReal snes_atol{0.0};
        PetscReal snes_rtol{0.0};
        PetscReal snes_stol{0.0};
        PetscInt snes_max_iterations{0};
        PetscInt snes_max_evaluations{0};
        FALL_N_PETSC_CHECK(SNESGetTolerances(snes_.get(), &snes_atol, &snes_rtol, &snes_stol,
                                             &snes_max_iterations, &snes_max_evaluations));
        diag.last_solver_snes_atol = static_cast<double>(snes_atol);
        diag.last_solver_snes_rtol = static_cast<double>(snes_rtol);
        diag.last_solver_snes_stol = static_cast<double>(snes_stol);
        diag.last_solver_snes_max_iterations = static_cast<int>(snes_max_iterations);
        diag.last_solver_snes_max_function_evaluations =
            static_cast<int>(snes_max_evaluations);

        KSP ksp{nullptr};
        FALL_N_PETSC_CHECK(SNESGetKSP(snes_.get(), &ksp));
        KSPType ksp_type{nullptr};
        FALL_N_PETSC_CHECK(KSPGetType(ksp, &ksp_type));
        diag.last_solver_ksp_type = name(ksp_type);
        PC pc{nullptr};
        FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
        PCType pc_type{nullptr};
        FALL_N_PETSC_CHECK(PCGetType(pc, &pc_type));
        diag.last_solver_pc_type = name(pc_type);
        diag.last_solver_ksp_rtol = profile.linear_tuning.rtol;
        diag.last_solver_ksp_atol = profile.linear_tuning.atol;
        diag.last_solver_ksp_dtol = profile.linear_tuning.dtol;
        diag.last_solver_ksp_max_iterations =
            profile.linear_tuning.max_iter;
        KSPConvergedReason ksp_reason{KSP_CONVERGED_ITERATING};
        PetscInt ksp_iterations{0};
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp, &ksp_reason));
        FALL_N_PETSC_CHECK(KSPGetIterationNumber(ksp, &ksp_iterations));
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

    /// Context that SNES passes to FormResidual and FormJacobian; setup() fills it.
    ///
    /// It points into this analysis, which is why the analysis cannot be copied or moved.
    struct Context {
        ModelType* model;                         ///< model being solved; not owned
        Vec     f_ext;                            ///< f_ext of the analysis; borrowed handle
        ResidualHook* residual_hook;              ///< residual hook of the analysis
        GlobalResidualHook* global_residual_hook; ///< global residual hook of the analysis
        JacobianHook* jacobian_hook;              ///< Jacobian hook of the analysis

        // Scratch per element for the local-kernel assembly, resized on first use. The
        // capacity is kept across SNES iterations, so the Newton loop does not reallocate.
        std::vector<Eigen::VectorXd> u_e{};  ///< element displacements u_e
        std::vector<Eigen::VectorXd> f_e{};  ///< element internal forces f_e
        std::vector<Eigen::MatrixXd> K_e{};  ///< element tangents K_T,e
    } ctx_{};  ///< context of the SNES callbacks

    /// SNES residual callback: R(u) = f_int(u) − f_ext into R_out (assemble_residual_).
    ///
    /// The body runs inside petsc::guard, so no exception unwinds through PETSc. A trial state
    /// outside a material's domain (util::DomainError) is reported to SNES as a function domain
    /// error, so the line search shortens the step or SNESSolve stops with
    /// SNES_DIVERGED_FUNCTION_DOMAIN. Called with snes == nullptr (from assemble_residual), the
    /// DomainError is kept, and the FALL_N_PETSC_CHECK of the caller raises it.
    ///
    /// \param snes      solver that receives a domain error; null when called directly
    /// \param u_global  unknown u on the free degrees of freedom; not owned
    /// \param R_out     residual, with the layout of u; not owned
    /// \param ctx_ptr   the Context of this analysis
    /// \return PETSC_SUCCESS, or PETSC_ERR_LIB when the body threw anything else
    static PetscErrorCode FormResidual(
        SNES snes, Vec u_global, Vec R_out, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, [&] {
            assemble_residual_(static_cast<Context*>(ctx_ptr), u_global, R_out);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles R(u) = f_int(u) − f_ext into R_out.
    ///
    /// Stages: the local field, u scattered to the local vector plus the prescribed values;
    /// the internal forces f_e of the elements into a local vector (in parallel with the local
    /// kernel, one element at a time otherwise); the residual hook; the scatter to the global
    /// vector; the global residual hook; the assembly of R_out; the subtraction of f_ext.
    /// The local vectors go back to the DM also when an element throws.
    ///
    /// \throws util::DomainError or any other exception of an element or a hook, and
    ///         petsc::Error when a PETSc call fails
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

    /// SNES Jacobian callback: K_T(u) into J_mat (assemble_jacobian_).
    ///
    /// The body runs inside petsc::guard. A util::DomainError is reported to SNES as a
    /// Jacobian domain error, after the matrix is assembled with what was inserted, so
    /// SNESSolve stops with SNES_DIVERGED_JACOBIAN_DOMAIN. Only J_mat is filled: setup()
    /// registers K_ as both the Jacobian and the preconditioning matrix, so P_mat is the same
    /// matrix. Called with snes == nullptr (from assemble_K_T), the DomainError is kept, and
    /// the FALL_N_PETSC_CHECK of the caller raises it.
    ///
    /// \param snes      solver that receives a domain error; null when called directly
    /// \param u_global  unknown u on the free degrees of freedom; not owned
    /// \param J_mat     tangent K_T to fill, with the layout of the DM; not owned
    /// \param P_mat     preconditioning matrix; only assembled by the guard on a domain error
    /// \param ctx_ptr   the Context of this analysis
    /// \return PETSC_SUCCESS, or PETSC_ERR_LIB when the body threw anything else
    static PetscErrorCode FormJacobian(
        SNES snes, Vec u_global, Mat J_mat, Mat P_mat, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, J_mat, P_mat, [&] {
            assemble_jacobian_(static_cast<Context*>(ctx_ptr), u_global, J_mat);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles the tangent stiffness K_T(u) = ∂R/∂u into J_mat.
    ///
    /// The matrix is zeroed; each element adds its K_T,e, which it builds from the material
    /// tangent D of its points (the elastic D with mat::ElasticUpdate, the algorithmic
    /// consistent tangent with mat::InelasticUpdate) [SimoTaylor1985_ConsistentTangent]; the
    /// Jacobian hook adds its terms; the matrix is assembled (MAT_FINAL_ASSEMBLY). Elements
    /// with the local kernel are evaluated in parallel and inserted one after the other.
    ///
    /// \throws util::DomainError or any other exception of an element or a hook, and
    ///         petsc::Error when a PETSc call fails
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

    /// Copies u into the model, adding the prescribed values.
    ///
    /// The displacement of the model becomes u scattered to the local vector plus the
    /// prescribed values.
    ///
    /// It commits no material state and does not update the strains. The PETSc calls are not
    /// checked.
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

    /// Commits the material state of every element at u and copies u into the model.
    ///
    /// The model commits every element at the local field, u plus the prescribed values
    /// (Model::commit). The PETSc calls are not checked, and the local vector is not returned to
    /// the DM when an element throws.
    void commit_materials() {
        DM dm = model_->dm();

        Vec u_local;
        DMGetLocalVector(dm, &u_local);
        VecSet(u_local, 0.0);
        DMGlobalToLocal(dm, u_, INSERT_VALUES, u_local);
        VecAXPY(u_local, 1.0, model_->prescribed());

        model_->commit(u_local);

        VecSet(model_->displacement(), 0.0);
        VecCopy(u_local, model_->displacement());
        DMRestoreLocalVector(dm, &u_local);
    }

public:

    /// Model that the analysis solves.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// Model that the analysis solves, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// Chooses whether accepted steps commit the material state.
    ///
    /// \param rule  solve::CommitRule::automatic (the default): every accepted step commits the
    ///              material state of every element and calls the step callbacks.
    ///              solve::CommitRule::manual: an accepted step only copies its solution into
    ///              the model, the trial state stays uncommitted, no step callback or observer
    ///              on_step runs, and the caller commits with commit(). As every attempt of the
    ///              incremental path first reverts the trial state, the sub-increments of a
    ///              requested step are then not committed between one another, and the
    ///              material update of the step spans it whole from the last committed state.
    void set_commit_rule(solve::CommitRule rule) {
        commit_rule_ = (rule == solve::CommitRule::automatic);
    }
    /// Who commits the material state of an accepted step; see set_commit_rule.
    [[nodiscard]] solve::CommitRule commit_rule() const noexcept {
        return commit_rule_ ? solve::CommitRule::automatic : solve::CommitRule::manual;
    }

    /// Commits the trial state of the materials at u; the commit of solve::CommitRule::manual.
    ///
    /// It also recomputes the strains of the material points.
    void commit() {
        commit_materials();
        model_->update_strains();
    }

    /// Copy of the state of the analysis and of its model (see Checkpoint for what it holds).
    ///
    /// \return owned copies, independent of the analysis once the call returns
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

    /// Puts back a state made by checkpoint().
    ///
    /// It sets the analysis up if needed, reverts the trial state of the materials, copies
    /// the vectors of the checkpoint (each one that exists on both sides), restores the step
    /// counters, Δp, the secant history and the previous report, and finally the model
    /// (Model::restore, which also recomputes the strains). The configuration is kept.
    ///
    /// \param checkpoint  copy taken from this analysis, or from one on the same model layout
    ///                    (not checked)
    void restore(const checkpoint_type& checkpoint) {
        setup();
        model_->revert();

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

    /// Sets the step callback; an empty function removes it.
    ///
    /// It runs after every accepted requested step when commit_rule() is true, with the steps
    /// taken, the p reached and the model.
    void set_step_callback(StepCallback cb) { step_callback_ = std::move(cb); }
    /// Sets the failure callback; an empty function removes it.
    ///
    /// It runs when every profile failed on a sub-increment, before the rollback, with the
    /// model holding the failed iterate and the report so far.
    void set_failure_callback(FailureCallback cb) {
        failure_callback_ = std::move(cb);
    }

    /// Sets the residual hook (see ResidualHook); an empty function removes it.
    void set_residual_hook(ResidualHook hook) { residual_hook_ = std::move(hook); }
    /// Sets the global residual hook (see GlobalResidualHook); an empty function removes it.
    void set_global_hook(GlobalResidualHook hook) {
        global_residual_hook_ = std::move(hook);
    }
    /// Sets the Jacobian hook (see JacobianHook); an empty function removes it.
    void set_jacobian_hook(JacobianHook hook) { jacobian_hook_ = std::move(hook); }

    /// Sets an observer of the incremental path.
    ///
    /// on_start and on_end run around solve_incremental, and on_step after every accepted
    /// step when commit_rule() is true.
    ///
    /// \tparam Obs  type with on_start(const ModelType&), on_step(const solve::StepEvent&,
    ///              const ModelType&) and on_end(const ModelType&), such as
    ///              solve::CompositeObserver or solve::DynamicObserverList (checked at compile
    ///              time)
    /// \param obs   observer, kept by reference; it must outlive the analysis or the next
    ///              set_observer call (not checked)
    template <typename Obs>
    void set_observer(Obs& obs) {
        observer_ = solve::detail::make_callbacks<ModelType>(obs);
    }

    /// Sets the observer callbacks directly; each of the three may be empty.
    void set_observer(solve::detail::Callbacks<ModelType> cb) {
        observer_ = std::move(cb);
    }

    /// Raw SNES handle, not owned by the caller.
    ///
    /// Exposed for tests that inspect the solver object itself, for example its communicator.
    SNES snes() const noexcept { return snes_.get(); }

    /// SNES reason of the last SNESSolve (positive: converged). The PETSc call is not checked.
    SNESConvergedReason converged_reason() const {
        SNESConvergedReason reason;
        SNESGetConvergedReason(snes_, &reason);
        return reason;
    }

    /// SNES iterations of the last SNESSolve, of one attempt only.
    ///
    /// StepReport::num_iter sums the accepted sub-increments instead. The PETSc call is not
    /// checked.
    PetscInt num_iter() const {
        PetscInt its;
        SNESGetIterationNumber(snes_, &its);
        return its;
    }

    /// ‖R‖₂ of the residual vector that SNES holds, R at its last iterate, in the units of R.
    ///
    /// \return 0 before setup(); the PETSc calls are not checked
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

    /// Borrowed handle of the unknown u, the global vector that SNES updates.
    ///
    /// Continuation kernels outside SNES seed their own algebra from it. The handle is not
    /// owned and stays valid while the analysis lives. It sets the analysis up if needed.
    [[nodiscard]] Vec solution()
    {
        setup();
        return u_.get();
    }

    /// Borrowed handle of the external force f_ext at the current p, a global vector [F].
    [[nodiscard]] Vec external_force()
    {
        setup();
        return f_ext_.get();
    }

    /// Borrowed handle of the tangent K_T that SNES fills and solves with.
    [[nodiscard]] Mat K_T()
    {
        setup();
        return K_.get();
    }

    /// Owned copy of the unknown u.
    [[nodiscard]] petsc::OwnedVec copy_solution()
    {
        setup();
        petsc::OwnedVec out;
        FALL_N_PETSC_CHECK(VecDuplicate(u_.get(), out.ptr()));
        FALL_N_PETSC_CHECK(VecCopy(u_.get(), out.get()));
        return out;
    }

    /// Owned global vector with the layout of u, zero.
    [[nodiscard]] petsc::OwnedVec make_vector()
    {
        setup();
        petsc::OwnedVec out;
        FALL_N_PETSC_CHECK(VecDuplicate(u_.get(), out.ptr()));
        FALL_N_PETSC_CHECK(VecSet(out.get(), 0.0));
        return out;
    }

    /// Owned matrix with the layout of K_T (DMCreateMatrix), not assembled.
    ///
    /// It accepts nonzeros outside its preallocation.
    [[nodiscard]] petsc::OwnedMat make_K_T()
    {
        setup();
        petsc::OwnedMat out;
        FALL_N_PETSC_CHECK(DMCreateMatrix(model_->dm(), out.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(
            out.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        return out;
    }

    /// Replaces u and copies it into the model, without commit or strain update.
    ///
    /// For an external continuation kernel that wants the model to show a correction it has
    /// not accepted yet.
    ///
    /// \param source  global vector with the layout of u; not owned
    void set_solution(Vec source)
    {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(source, u_.get()));
        sync_model();
    }

    /// Applies the control law of begin_incremental at a trial p.
    ///
    /// f_ext and the prescribed values of the model take their values at p.
    ///
    /// time() does not change, nothing is committed and SNESSolve is not called. The law is
    /// the same absolute law the SNES path applies, so a kernel that calls this sees exactly
    /// the loads and imposed displacements of the incremental path.
    ///
    /// \param p  control parameter [-]
    /// \throws std::logic_error when begin_incremental has not run (checked)
    void apply_control(double p)
    {
        setup();
        if (!active_ || !apply_fn_ || !f_ref_) {
            throw std::logic_error(
                "NonlinearAnalysis::apply_control "
                "requires begin_incremental(...) first");
        }
        apply_fn_(p, f_ref_, f_ext_, model_);
        ctx_.f_ext = f_ext_;
    }

    /// Evaluates R(u) = f_int(u) − f_ext with the assembly that SNES uses.
    ///
    /// f_ext and the prescribed values are those that apply_control left. Nothing is
    /// committed: a kernel that tries states checkpoints and restores around the ones it
    /// rejects, as the incremental path does.
    ///
    /// \param u_global      unknown with the layout of u; not owned
    /// \param residual_out  residual, same layout; not owned
    /// \throws util::DomainError for a trial state outside a material's domain, which the
    ///         continuation kernels treat as a failed step; petsc::Error when PETSc fails
    void assemble_residual(Vec u_global, Vec residual_out)
    {
        setup();
        FALL_N_PETSC_CHECK(
            FormResidual(nullptr, u_global, residual_out, &ctx_));
    }

    /// Evaluates K_T(u) with the assembly that SNES uses.
    ///
    /// \param u_global     unknown with the layout of u; not owned
    /// \param tangent_out  matrix with the layout of K_T (make_K_T); not owned
    /// \throws util::DomainError as assemble_residual does; petsc::Error when PETSc fails
    void assemble_K_T(Vec u_global, Mat tangent_out)
    {
        setup();
        FALL_N_PETSC_CHECK(
            FormJacobian(nullptr, u_global, tangent_out, tangent_out, &ctx_));
    }

    /// Reverts the trial state of the materials to the last committed one.
    ///
    /// For external continuation kernels; the incremental path takes the same step after a
    /// failed attempt.
    void revert()
    {
        model_->revert();
    }

    /// Accepts a solution that an external kernel computed, as the end of one step at p.
    ///
    /// The seam of the continuation kernels that reuse this assembly without SNESSolve:
    /// solve::RegularizedNewton and the energy minimizer call it through their adapters. It
    /// copies the solution into u and into the model, commits the material state when
    /// commit_rule() is true, sets time() to accepted_p, counts one step, stores diagnostics
    /// as report() and as the previous report, recomputes the strains and calls the step
    /// callbacks (when commit_rule() is true).
    ///
    /// Known limitation: it checks neither the residual of accepted_solution nor
    /// diagnostics.converged, and it sets converged to true. The regularized Newton
    /// continuation also calls it for a state whose residual is only below its acceptance
    /// floor (RegularizedOptions::accept_atol) and did not meet its convergence tolerances;
    /// that state is committed and reported as converged. The secant history of the
    /// predictor and the increment Δp do not change.
    ///
    /// \param accepted_solution  global vector with the layout of u; not owned
    /// \param accepted_p         control parameter of the solution [-]
    /// \param diagnostics        report of the kernel; time_target, last_attempt_p_target,
    ///                           num_substeps (at least 1) and converged are overwritten
    /// \pre the control law was applied at accepted_p (apply_control), so f_ext and the
    ///      prescribed values match the solution (not checked)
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

    /// Sets the model up (Model::setup, which does nothing when it has run), creates the
    /// vectors and the matrix, assembles f_ext and registers the SNES callbacks.
    ///
    /// It runs once; each further call returns at once.
    ///
    /// f_ext is assembled here from Model::loads(), once: loads added to the model after the
    /// first setup() do not reach f_ext, which from then on changes only through the control
    /// law and restore(). Every public operation that needs the vectors calls it.
    void setup() {
        if (is_setup_) return;

        model_->setup();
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

    /// Report of the last solve(), requested step or accept().
    [[nodiscard]] const StepReport&
    report() const noexcept
    {
        return report_;
    }

    /// Sets the solver profiles, tried in this order; an empty list selects the default.
    ///
    /// The default is Newton with backtracking line search and a direct LU solve. The first
    /// profile is the primary, which the PETSc options override; the others are fallbacks,
    /// which they do not (see the class description).
    void set_profiles(std::vector<NonlinearSolveProfile> profiles)
    {
        profiles_ = std::move(profiles);
    }

    /// Solver profiles as set; empty when the default list is in use.
    [[nodiscard]] const std::vector<NonlinearSolveProfile>&
    profiles() const noexcept
    {
        return profiles_;
    }

    /// Sets the predictor of the incremental path (solve::PredictorOptions).
    void set_predictor(IncrementPredictorSettings settings)
    {
        predictor_ = settings;
    }

    /// Predictor settings of the incremental path.
    [[nodiscard]] const IncrementPredictorSettings&
    predictor() const noexcept
    {
        return predictor_;
    }

    /// Timer of the stages "setup", "solve" and "commit" of solve().
    ///
    /// The incremental path does not time.
    const util::Timer& timer() const { return timer_; }
    /// Timer of the stages of solve(), writable.
          util::Timer& timer()       { return timer_; }

    /// Solves R(u) = 0 for the whole load in one step, starting from u = 0.
    ///
    /// The profiles are tried in order until one attempt is accepted, the first with the PETSc
    /// options on top (see the class description). The first starts from
    /// u = 0, and each following one starts from the iterate where the previous one stopped,
    /// without reverting the material trial state in between. An accepted attempt commits the
    /// material state (or only copies the solution, with commit_rule() false) and recomputes
    /// the strains. When every profile fails, the material trial state is reverted, u keeps
    /// the last SNES iterate, the displacement of the model is left as it was, and its
    /// strains are recomputed from it. time(), num_steps(), the callbacks and the observer
    /// are not involved. f_ext is used as it stands: the loads assembled by the first
    /// setup(), or what an incremental run or apply_control left in it.
    ///
    /// \return true when an attempt was accepted, also by the small-residual rule (see
    ///         report().by_residual); false otherwise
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
        const auto& profiles = active_profiles();
        for (const auto& profile : profiles) {
            apply_solve_profile_(profile, &profile == &profiles.front());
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
            // Accepted (converged, or by the small-residual rule): commit
            timer_.start("commit");
            if (commit_rule_)
                commit_materials();
            else
                sync_model();
            timer_.stop("commit");
            report_.converged = true;
            if (acceptance.by_residual) {
                trace(util::Level::info,
                    "solve() accepted small-residual "
                    "policy (reason={}, ||F||={:.6e} <= {:.6e})",
                    static_cast<int>(reason),
                    norm,
                    acceptance.residual_limit);
            }
            model_->update_strains();
            return true;
        }

        // Every profile failed: revert the material state, commit nothing
        model_->revert();
        trace(util::Level::warning,
            "solve() DIVERGED (reason={})",
            static_cast<int>(reason));
        model_->update_strains();  // strains of the displacement the model kept
        return false;
    }

    /// Incremental solve under load control, with solve::LoadControl.
    ///
    /// \param steps  requested steps and bisection levels
    /// \return true when every requested step was accepted
    bool solve_incremental(solve::Steps steps) {
        return solve_incremental(steps, solve::LoadControl{});
    }

    /// Incremental solve of p from 0 to 1 in num_steps requested steps under a control law.
    ///
    /// It calls begin_incremental, then the observer's on_start, then advances to
    /// p_k = k / num_steps for k = 1, …, num_steps, and calls on_end. At each p the law sets
    /// f_ext and the prescribed values, and SNES solves R(u) = 0 from the previous accepted
    /// u [Crisfield1991_NLFEA_Vol1]. A sub-increment [p_a, p_b] whose profiles all fail is
    /// undone and split into [p_a, p_m] and [p_m, p_b], p_m = (p_a + p_b)/2, recursively up to
    /// max_bisections levels; with an adaptive increment, the step is also cut back. The run
    /// stops at the first requested step that still fails, which is undone as a whole.
    ///
    /// Examples: `solve_incremental({.count = 10})`;
    /// `solve_incremental({.count = 20, .max_bisections = 4}, solve::LoadControl{})`;
    /// `solve_incremental({.count = 20}, solve::DisplacementControl{...})`;
    /// `solve_incremental({.count = 10}, solve::make_control(law))`.
    ///
    /// \tparam CS     control law modeling solve::Control<CS, ModelType> (checked)
    /// \param steps   requested steps, count positive (not checked), and bisection levels
    /// \param scheme  control law, moved into the analysis
    /// \return true when every requested step was accepted
    template <typename CS>
    bool solve_incremental(solve::Steps steps, CS scheme) {
        static_assert(solve::Control<CS, ModelType>,
            "CS must satisfy solve::Control<CS, ModelType>");

        const int num_steps = steps.count;
        const int max_bisections = steps.max_bisections;
        begin_incremental(steps, std::move(scheme));
        bool all_ok = true;

        trace(util::Level::info,
            "Incremental solve: {} steps, max bisection depth = {}",
            num_steps, max_bisections);

        if (observer_.on_start) observer_.on_start(*model_);

        for (int step = 1; step <= num_steps; ++step) {
            const double p_target = static_cast<double>(step) / num_steps;

            trace(util::Level::info,
                "Step {}/{}: p = {:.4f} → {:.4f}",
                step, num_steps, time_, p_target);

            report_ = StepReport{
                .time_start = time_,
                .time_target = p_target,
            };

            if (!advance_to(p_target)) {
                all_ok = false;
                trace(util::Level::warning,
                    "ABORT at step {}/{} (p={:.4f}) — "
                    "bisection exhausted after {} levels",
                    step, num_steps, p_target, max_bisections);
                break;
            }
        }

        trace(util::Level::info,
            "Incremental solve {} at p = {:.4f}",
            all_ok ? "COMPLETED" : "ABORTED", time_);

        if (observer_.on_end) observer_.on_end(*model_);

        return all_ok;
    }

private:

    /// Advances from p_current to p_target through the profile list, bisecting on failure.
    ///
    /// For each profile: revert the trial state, apply the control law at p_target, set the
    /// initial guess (predict), write the profile (with the PETSc options on top for the
    /// primary, see the class description), run SNESSolve, record the attempt. The first
    /// accepted attempt commits (or only syncs, with commit_rule() false), stores the secant
    /// history and adds its iterations to the report. When all fail: the failed iterate goes
    /// into the model for the failure callback; then u, the trial state and the control law
    /// return to p_current. With budget left, [p_current, p_target] is split at its midpoint
    /// and each half is advanced with one level less; a failed first half stops the recursion.
    /// The halves already accepted stay committed; advance_to undoes them on failure.
    ///
    /// \param p_current        start of the interval; the analysis is at this p [-]
    /// \param p_target         end of the interval [-]
    /// \param bisections_left  bisection levels still allowed
    /// \param bisection_level  depth of this call; 0 for a whole sub-increment
    /// \return true when the whole interval was accepted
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

        const auto& profiles = active_profiles();
        for (const auto& profile : profiles) {
            const bool primary = &profile == &profiles.front();
            model_->revert();
            apply_fn_(p_target, f_ref_, f_ext_, model_);
            ctx_.f_ext = f_ext_;
            const bool used_predictor = predict(
                U_snap.get(), p_current, p_target, bisection_level, profile, primary);
            apply_solve_profile_(profile, primary);

            trace(util::Level::debug,
                "trying solver profile '{}' at p={:.6f} ({} guess)",
                profile.label,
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
                trace(util::Level::debug,
                    "p={:.6f}  converged  (profile={}, reason={}, {} iterations{})",
                    p_target,
                    profile.label,
                    static_cast<int>(reason),
                    static_cast<int>(its),
                    acceptance.by_residual
                        ? ", accepted-by-small-residual-policy"
                        : "");
                return true;
            }
        }

        // Put the failed trial state into the model before the rollback, so that the
        // failure callback can inspect the section and fiber state that exhausted this
        // sub-increment.
        sync_model();
        if (failure_callback_) {
            failure_callback_(*model_, report_);
        }

        VecCopy(U_snap, u_);
        model_->revert();

        apply_fn_(p_current, f_ref_, f_ext_, model_);
        ctx_.f_ext = f_ext_;
        sync_model();

        trace(util::Level::info,
            "p={:.6f}  DIVERGED   (profile={}, reason={}, {} iterations)",
            p_target,
            report_.last_solver_profile_label,
            static_cast<int>(reason),
            static_cast<int>(its));
        report_.num_failures += 1;
        report_.converged = false;

        if (bisections_left <= 0) {
            trace(util::Level::info,
                "No bisection budget remaining at p={:.6f}.",
                p_target);
            return false;
        }

        double p_mid = 0.5 * (p_current + p_target);

        trace(util::Level::info,
            "Bisecting: p = {:.6f} → {:.6f} → {:.6f}  "
            "(depth remaining: {})",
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

    /// Calls the step callback and the observer's on_step, when commit_rule() is true.
    ///
    /// They receive the step count, p and u.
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

    /// Advances one requested step, from time() to requested_target clamped to [time(), 1].
    ///
    /// It takes a checkpoint first. Without an adaptive increment the whole interval goes to
    /// bisect_step. With one, it advances in sub-increments of the clamped Δp and, when one
    /// fails, retries it with its size times cut_factor (at most max_cuts times, never below
    /// min_time_step, and only while the clamped size still shrinks). A step that still
    /// fails is undone as a whole (restore) and reported not converged. A step that succeeds
    /// counts one step, adapts Δp (adapt_time_step), becomes the previous report, calls the
    /// step callbacks and recomputes the strains.
    ///
    /// \param requested_target  p to reach [-]
    /// \return true when the step was accepted; false when it failed or when the clamped
    ///         target is not more than 1e-14 past time()
    bool advance_to(double requested_target)
    {
        constexpr double tol = 1.0e-14;

        const double outer_target = std::clamp(requested_target, time_, 1.0);
        if (outer_target <= time_ + tol) {
            return false;
        }

        const auto outer_checkpoint = checkpoint();
        double local_increment = outer_target - time_;
        if (step_options_) {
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

            if (!step_options_ ||
                cutbacks_used >= step_options_->max_cuts) {
                restore(outer_checkpoint);
                report_.converged = false;
                model_->update_strains();
                return false;
            }

            const double next_increment =
                clamp_time_step(
                    local_increment * step_options_->cut_factor);
            if (next_increment >= local_increment - tol ||
                next_increment < min_time_step() - tol) {
                restore(outer_checkpoint);
                report_.converged = false;
                model_->update_strains();
                return false;
            }

            used_cutback = true;
            ++cutbacks_used;
            trace(util::Level::info,
                "Requested-step cutback: Δp = {:.6f} → {:.6f}  "
                "(remaining to target: {:.6f}, cutback {}/{})",
                local_increment,
                next_increment,
                outer_target - time_,
                cutbacks_used,
                step_options_->max_cuts);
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

    /// Starts the incremental path under load control, with solve::LoadControl.
    ///
    /// \param steps  requested steps and bisection levels of the run
    void begin_incremental(solve::Steps steps) {
        begin_incremental(steps, solve::LoadControl{});
    }

    /// Starts the incremental path: p = 0, Δp = 1 / num_steps, and the control law installed.
    ///
    /// It sets the analysis up, sets u = 0, copies f_ext into f_ref (the reference load that
    /// the law scales), resets the step counter, the easy-step streak, the report and the
    /// predictor history, and stores the law. It does not reset the model, its committed
    /// material state or the configuration, and it does not apply the law at p = 0. f_ref is
    /// the f_ext found at the call: after the first setup() that is Model::loads(), but after
    /// an earlier incremental run it is what the control law of that run left in f_ext.
    ///
    /// \tparam CS     control law modeling solve::Control<CS, ModelType> (checked)
    /// \param steps   requested steps of the run, count positive (not checked), and bisection
    ///                levels allowed per sub-increment
    /// \param scheme  control law, moved into the analysis
    template <typename CS>
    void begin_incremental(solve::Steps steps, CS scheme) {
        static_assert(solve::Control<CS, ModelType>,
            "CS must satisfy solve::Control<CS, ModelType>");
        const int num_steps = steps.count;
        const int max_bisections = steps.max_bisections;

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
            double p, Vec ff, Vec fe, ModelType* m) mutable {
            s.apply(p, ff, fe, m);
        };

        active_ = true;

        trace(util::Level::info,
            "begin_incremental: {} steps (dp={:.6f}), "
            "max bisection depth = {}",
            num_steps, dt_, max_bisections_);
    }

    /// Advances one requested step of size Δp, to min(time() + Δp, 1).
    ///
    /// \pre begin_incremental has run (checked by assert in debug builds only)
    /// \return true when the step was accepted; false when it failed or p was already 1
    bool step() {
        assert(active_ &&
            "call begin_incremental() before step()");

        if (time_ >= 1.0 - 1.0e-14) {
            return false;
        }

        const double p_target = std::min(time_ + dt_, 1.0);

        trace(util::Level::info,
            "Step {}: p = {:.4f} → {:.4f}",
            step_ + 1, time_, p_target);

        report_ = StepReport{
            .time_start = time_,
            .time_target = p_target,
        };

        return advance_to(p_target);
    }

    /// Advances in steps of Δp until p reaches p_target, under the persistent director.
    ///
    /// \return StepVerdict::proceed when p_target was reached; the verdict of the director
    ///         when it returned pause or stop after a step; StepVerdict::stop when a step
    ///         failed, which also happens once p = 1 when p_target is above 1, or when Δp ≤ 0
    solve::StepVerdict step_to(double p_target) {
        return step_to(p_target, director_);
    }

    /// Advances in requested steps of Δp until p reaches p_target, under the given director.
    ///
    /// After each accepted step the director, when not empty, receives a StepEvent (steps
    /// taken, p, u, no velocity) and the model; a verdict other than proceed ends the call.
    ///
    /// \param p_target  control parameter to reach [-]; the last step is shortened to it
    /// \param director  director evaluated after every step; empty for none
    /// \pre begin_incremental has run (checked by assert in debug builds only)
    /// \return as step_to(double)
    solve::StepVerdict step_to(double p_target,
                                const solve::StepDirector<ModelType>& director)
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

    /// Advances n requested steps (step()) under the persistent director.
    ///
    /// \return StepVerdict::proceed after n steps; the verdict of the director when it
    ///         returned pause or stop; StepVerdict::stop when a step failed or p was already 1
    solve::StepVerdict step_n(int n) {
        return step_n(n, director_);
    }

    /// Advances n requested steps (step()) under the given director; empty for none.
    ///
    /// \pre begin_incremental has run (checked by assert in debug builds only)
    /// \return as step_n(int)
    solve::StepVerdict step_n(int n,
                               const solve::StepDirector<ModelType>& director)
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
    //  Accessors of the solve::Steppable concept
    // =================================================================

    /// Control parameter p reached [-]: 0 unloaded, 1 the full load of the control law.
    double time() const { return time_; }

    /// Steps taken since begin_incremental, counting the steps of accept().
    PetscInt num_steps() const { return static_cast<PetscInt>(step_); }


    // =================================================================
    //  Runtime reconfiguration
    // =================================================================

    /// Sets the persistent director of step_to(double) and step_n(int); empty for none.
    void set_director(solve::StepDirector<ModelType> dir) {
        director_ = std::move(dir);
    }

    /// Increment Δp of the next requested step [-].
    double time_step() const { return dt_; }

    /// Sets the increment Δp of the next requested step [-].
    ///
    /// The value is not checked; with an adaptive increment it is clamped when used.
    void set_time_step(double dp) { dt_ = dp; }

    /// Sets the adaptive increment of the requested steps; std::nullopt switches it off.
    ///
    /// \param settings  bounds, factors and thresholds of the increment, for example
    ///                  solve::AdaptiveSteps{}; empty for none, the default
    void set_step_options(std::optional<solve::AdaptiveSteps> settings)
    {
        step_options_ = std::move(settings);
    }

    /// Adaptive increment of the requested steps; empty when it is off.
    [[nodiscard]] const std::optional<solve::AdaptiveSteps>&
    step_options() const noexcept
    {
        return step_options_;
    }

    /// Switches the step trace of this analysis on or off.
    ///
    /// The trace goes through util::Log under the source "NonlinearAnalysis", which also
    /// filters it by level: the progress of the steps, the cutbacks and the bisections are at
    /// info, the attempts of each solver profile at debug, and the runs that stop at warning.
    /// It affects only the messages of this analysis; observers and summaries keep their own
    /// control.
    void set_log(solve::Trace trace) noexcept
    {
        log_ = (trace == solve::Trace::on);
    }


    // =================================================================
    //  State transfer
    // =================================================================

    /// Borrowed state for the next engine: u, no velocity, p and the step count.
    ///
    /// The vector is not owned and stays valid while this analysis lives; its next step
    /// overwrites it.
    solve::Handoff handoff() const {
        return solve::Handoff{
            .displacement = u_,
            .velocity     = nullptr,
            .time         = time_,
            .step         = static_cast<PetscInt>(step_)
        };
    }


    /// Creates the SNES on PETSC_COMM_WORLD, reads the options database and attaches the DM.
    ///
    /// \param model  model to solve; not owned, must outlive the analysis. setup() sets it up
    ///               (Model::setup) when its caller has not.
    explicit NonlinearAnalysis(ModelType& model) : NonlinearAnalysis(model, std::string_view{}) {}

    /// Creates the SNES on PETSC_COMM_WORLD with an options prefix, reads the options database
    /// and attaches the DM.
    ///
    /// The SNES, its line search, its KSP and PC and the KSP of the tangent predictor read only
    /// the options that start with the prefix (see solve::Profile), so the options meant for
    /// other solvers do not reach them. The library gives its internal analyses the prefix
    /// solve::local_options_prefix.
    ///
    /// \param model           model to solve; not owned, must outlive the analysis. setup()
    ///                        sets it up (Model::setup) when its caller has not.
    /// \param options_prefix  options prefix of the SNES, such as "local_"; empty for none
    NonlinearAnalysis(ModelType& model, std::string_view options_prefix)
        : model_{std::addressof(model)}
    {
        FALL_N_PETSC_CHECK(SNESCreate(PETSC_COMM_WORLD, snes_.ptr()));
        if (!options_prefix.empty()) {
            FALL_N_PETSC_CHECK(
                SNESSetOptionsPrefix(snes_.get(), std::string{options_prefix}.c_str()));
        }
        FALL_N_PETSC_CHECK(SNESSetFromOptions(snes_.get()));
        FALL_N_PETSC_CHECK(SNESSetDM(snes_.get(), model_->dm()));
    }

    /// An analysis needs a model.
    NonlinearAnalysis() = delete;

    /// Releases the SNES, the predictor KSP, the vectors and the matrix.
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
