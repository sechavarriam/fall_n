// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::NonlinearAnalysis, the nonlinear static analysis of a Model: it solves
/// R(u) = f_int(u) − f_ext = 0 with a PETSc SNES, in one step or in increments of a control
/// parameter p ∈ [0, 1], with bisection, adaptive increments, predictors and a list of solver
/// profiles, and records each step in a solve::StepReport [PETScUsersManual2026],
/// [Crisfield1991_NLFEA_Vol1].

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <concepts>
#include <petscsnes.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/Model.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/vec_bytes.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/log.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/StepReport.hh>
#include <fall_n/solve/detail/multigrid.hh>
#include <fall_n/solve/detail/record_attempt.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/Steps.hh>
#include <fall_n/solve/capabilities.hh>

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
/// [SimoTaylor1985_ConsistentTangent]. A contribution that is not an element, such as the
/// penalty ties of embedded bars, is a term of the model (Model::add_term) and enters R and
/// K_T with the elements.
///
/// Solver profiles. Before each SNES attempt the analysis writes a solve::Profile into its
/// SNES; the default is Newton with backtracking line search and a direct LU solve. An
/// attempt is accepted when the residual meets the tolerances of the profile, or when the
/// solve::ResidualAcceptance rule of the profile admits it; otherwise the next profile of the
/// list is tried, in the incremental path from the same start. A SNES that stops by the size of
/// its step has not met them (solve::Profile::assess).
///
/// PETSc options. The constructor reads the PETSc options database once (SNESSetFromOptions).
/// The first profile of the list is the primary: before each of its attempts the analysis
/// writes it and then applies the options database on top of it
/// (solve::detail::apply_user_options), so an option given on the command line, in
/// PETSC_OPTIONS or in a .petscrc file (-snes_type, -snes_rtol, -ksp_type, -pc_type,
/// -snes_linesearch_type, ...) wins over the primary profile. The later profiles are the
/// fallbacks: each is written without the options on top, so a fallback attempt runs the
/// method of its profile. A fallback resets what solve::Profile::write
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
/// (begin_incremental, then step, step_until or step_n; or solve_incremental) advances p from 0
/// to 1 through a control law that models solve::Control (load control by default) and sets
/// the load factor and the prescribed values of the model for each p. A sub-increment whose profiles all fail is
/// bisected up to max_bisections levels; with solve::StepSizing, a requested step is also cut
/// back; a requested step that still fails is undone as a whole. Continuation kernels outside
/// SNES (regularized Newton, energy minimization, bordered Newton) reuse the assembly through
/// apply_control, assemble_residual, assemble_K_T, revert and accept.
///
/// State of the model. With commit_rule() true, an accepted step is committed in the model:
/// its displacement and the material history of every element are accepted together
/// (Model::commit). With false, the solution stays as the trial displacement of the model
/// (Model::trial_displacement), with the trial history, and the caller commits it with
/// commit(). Model::displacement() shows committed states only. Every attempt of the incremental path
/// starts by reverting the trial state to the committed one, so no trial state of a failed
/// attempt survives.
///
/// Known limitations. An attempt that the small-residual rule accepts is committed and
/// reported as converged although SNES reported divergence (solve::StepReport::by_residual
/// tells it apart). accept() commits the state an external kernel hands it and reports it as
/// converged without checking its residual; see accept().
///
/// The analysis is built in place from a reference to the model, keeps its address, and is
/// neither default-constructible, copyable nor movable. The model must outlive it (not
/// checked). The template argument deduces from the model:
///
/// \code
/// NonlinearAnalysis nl{model};  // NonlinearAnalysis<decltype(model)>
/// \endcode
///
/// \tparam ModelType  problem that the analysis solves: a Model, a solve::Problem, or any
///                    type with the capabilities of the requires clause
template <typename ModelType>
    requires solve::ResidualAssembling<ModelType> && solve::TangentAssembling<ModelType> &&
             solve::HistoryCommitting<ModelType> && solve::StateCheckpointing<ModelType> &&
             solve::LoadScalable<ModelType>
class NonlinearAnalysis {
public:
    /// Problem type that the analysis solves, ModelType.
    using model_type = ModelType;
    /// Solver profile type, solve::Profile.
    using profile_type = solve::Profile;
    /// Predictor kind, solve::Predictor.
    using predictor_type = solve::Predictor;
    /// Predictor settings, solve::PredictorOptions.
    using predictor_options_type = solve::PredictorOptions;
    /// Report of a requested step, solve::StepReport.
    using report_type = solve::StepReport;

private:
    ModelType* model_;        ///< model being solved; not owned, never null
    petsc::OwnedSNES snes_{}; ///< nonlinear solver, created by the constructor

    petsc::OwnedUnknowns u_{}; ///< unknown u on the free degrees of freedom [L] (rotations [rad])
    petsc::OwnedUnknowns r_{}; ///< residual R that SNES evaluates into, in the units of R
    /// Global tangent stiffness K_T; SNES uses it as Jacobian and as preconditioning matrix.
    petsc::OwnedMat K_{};

    /// setup() has created the vectors, the matrix and the SNES callbacks.
    bool is_setup_{false};

    /// Wall-clock time of the stages "setup", "solve" and "commit" of solve().
    util::Timer timer_;

    /// Step callback: (number of steps taken, p, model), after every accepted requested step.
    using StepCallback = std::function<void(int, double, const ModelType&)>;
    StepCallback step_callback_{}; ///< step callback; empty for none
    /// Failure callback, run when every profile failed on a sub-increment.
    ///
    /// Arguments: the model holding the failed iterate and the report so far.
    using FailureCallback = std::function<void(const ModelType&, const solve::StepReport&)>;
    FailureCallback failure_callback_{}; ///< failure callback; empty for none

    /// Observer callbacks; each of on_start, on_step and on_end may be empty.
    ///
    /// on_start and on_end run around solve_incremental, on_step after every accepted step.
    solve::detail::Callbacks<ModelType> observer_{};

    /// Type-erased control law (p, model).
    ///
    /// It sets the load factor and the prescribed values of the model for the control
    /// parameter p.
    using control_type = std::function<void(double, ModelType*)>;
    control_type apply_fn_{}; ///< control law of begin_incremental; empty before
    double time_{0.0};        ///< control parameter p reached [-]
    int step_{0};             ///< steps taken since begin_incremental
    double dt_{0.0};          ///< increment Δp of the next requested step [-]
    int max_bisections_{4};   ///< bisection levels allowed per sub-increment
    bool active_{false};      ///< begin_incremental has run
    /// true: accepted steps commit the material state; false: they only update the model.
    bool commit_rule_{true};
    bool notify_{true}; ///< true: an accepted step calls the step callback and on_step
    bool log_{true};    ///< emit the step trace through util::log
    /// Adaptive increment of the requested steps; empty, the default, for none.
    std::optional<solve::StepSizing> step_sizing_{};
    double dt0_{0.0};    ///< increment set by begin_incremental, Δp₀ [-]
    int easy_streak_{0}; ///< easy steps in a row
    /// Persistent director of step_until and step_n; empty for none.
    solve::StepDirector<ModelType> director_{};
    /// Profiles in the order they are tried; empty selects the default list.
    std::vector<profile_type> profiles_{};
    predictor_options_type predictor_{}; ///< predictor settings
    /// u_prior: the solution at the start of the last accepted sub-increment.
    petsc::OwnedUnknowns u_prior_{};
    petsc::OwnedUnknowns du_pred_{}; ///< work vector of the secant predictor, u_n − u_prior
    /// Work vector of the tangent predictor: R(u_n), then the solution Δu.
    petsc::OwnedUnknowns r_pred_{};
    /// Work vector of the tangent predictor: the right-hand side −R(u_n).
    petsc::OwnedUnknowns du_lin_{};
    /// KSP of the tangent predictor, configured with the profile of the attempt; its options
    /// prefix is that of the analysis, then solve::predictor_options_prefix, then the prefix
    /// of the profile.
    petsc::OwnedKSP ksp_pred_{};
    double time_prior_{0.0}; ///< p_prior, the control parameter of u_prior [-]
    bool has_prior_{false};  ///< u_prior holds an accepted state
    /// Report of the previous requested step, read by the adaptive-secant predictor.
    solve::StepReport prior_report_{};

public:
    /// Copy of the state of the analysis and its model, for checkpoint() and restore().
    ///
    /// Every member is an owned copy. It does not hold the configuration (profiles,
    /// predictor, step options, commit rule, callbacks, director) or the control law. The
    /// initial increment Δp₀ and the easy-step streak are for resume(): restore() leaves those
    /// of the analysis as they are.
    struct Checkpoint {
        /// Model::checkpoint: displacement, prescribed values, loads, elements and materials.
        typename ModelType::checkpoint_type model;
        petsc::OwnedUnknowns displacement{}; ///< copy of u; empty before setup()
        /// Copy of u_prior; empty without secant history.
        petsc::OwnedUnknowns prior_displacement{};
        double time{0.0};       ///< control parameter p reached [-]
        double prior_time{0.0}; ///< p of prior_displacement [-]
        int num_steps{0};       ///< steps taken since begin_incremental
        double time_step{0.0};  ///< increment Δp of the next requested step [-]
        int max_bisections{0};  ///< bisection levels allowed per sub-increment
        bool active{false};     ///< begin_incremental had run
        /// prior_displacement holds an accepted state.
        bool has_prior{false};
        solve::StepReport prior_report{}; ///< report of the previous requested step
        double first_step{0.0};           ///< initial increment Δp₀ of the run [-]
        int easy_streak{0};               ///< easy steps in a row

        /// Name of a type of the state without a form as bytes; empty when there is none
        /// (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const
            requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
        {
            return model.unwritable_type();
        }

        /// Appends the bytes of the state.
        void write(util::ByteWriter& out) const
            requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
        {
            model.write(out);
            petsc::detail::write_vec(out, displacement);
            petsc::detail::write_vec(out, prior_displacement);
            for (const double value : {time, prior_time, time_step, first_step}) {
                out.write(value);
            }
            for (const int value :
                 {num_steps, max_bisections, easy_streak, prior_report.num_substeps,
                  prior_report.bisection_depth, prior_report.num_iter, prior_report.num_failures}) {
                out.write(value);
            }
            out.write(active);
            out.write(has_prior);
        }

        /// Replaces the state with that of the bytes that write appended. The checkpoint is one
        /// just taken from the analysis that will take the state, set up.
        ///
        /// \throws fall_n::Error of kind io when the bytes are of another problem or end early
        void read(util::ByteReader& in)
            requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
        {
            model.read(in);
            petsc::detail::read_vec(in, displacement);
            petsc::detail::read_vec(in, prior_displacement, displacement);
            for (double* const value : {&time, &prior_time, &time_step, &first_step}) {
                in.read(*value);
            }
            for (int* const value : {&num_steps, &max_bisections, &easy_streak,
                                     &prior_report.num_substeps, &prior_report.bisection_depth,
                                     &prior_report.num_iter, &prior_report.num_failures}) {
                in.read(*value);
            }
            in.read(active);
            in.read(has_prior);
        }
    };

    /// Checkpoint type of the solve::Checkpointable concept.
    using checkpoint_type = Checkpoint;

private:
    solve::StepReport report_{};             ///< report of the current or last step
    solve::detail::RestartWriter restart_{}; ///< restart file; none by default

    /// Name of the analysis in a restart file.
    static constexpr std::string_view restart_kind = "NonlinearAnalysis";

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
            util::log(level, "NonlinearAnalysis", std::format(fmt, std::forward<Args>(args)...));
        }
    }

    /// Smallest increment Δp [-] of the adaptive increment.
    ///
    /// 0 without an adaptive increment; its min_dt when given; otherwise
    /// Δp₀ · 2^−(max_bisections+3), three halvings finer than bisection alone reaches, and at
    /// least 1e-12.
    [[nodiscard]] double min_time_step() const noexcept
    {
        if (!step_sizing_) {
            return 0.0;
        }
        if (step_sizing_->min_dt) {
            return *step_sizing_->min_dt;
        }
        const auto bisection_floor =
            std::ldexp(dt0_ > 0.0 ? dt0_ : dt_, -(std::max(max_bisections_, 0) + 3));
        return std::max(bisection_floor, 1.0e-12);
    }

    /// Largest increment Δp [-] of the adaptive increment.
    ///
    /// 1 without an adaptive increment; its max_dt when given; otherwise Δp₀, or 1 before
    /// begin_incremental.
    [[nodiscard]] double max_time_step() const noexcept
    {
        if (!step_sizing_) {
            return 1.0;
        }
        if (step_sizing_->max_dt) {
            return *step_sizing_->max_dt;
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
        if (!step_sizing_) {
            return value;
        }
        return std::clamp(value, min_time_step(), max_time_step());
    }

    /// Forgets the predictor history and releases the predictor work vectors and KSP.
    ///
    /// The secant history and the previous report are cleared.
    void reset_predictor()
    {
        u_prior_ = petsc::OwnedUnknowns{};
        du_pred_ = petsc::OwnedUnknowns{};
        r_pred_ = petsc::OwnedUnknowns{};
        du_lin_ = petsc::OwnedUnknowns{};
        ksp_pred_ = petsc::OwnedKSP{};
        time_prior_ = 0.0;
        has_prior_ = false;
        prior_report_ = solve::StepReport{};
    }

    /// Stores the start of an accepted sub-increment as the secant history (u_prior, p_prior).
    ///
    /// \param u_previous  solution at the start of the sub-increment; nothing happens when null
    /// \param p_previous  its control parameter [-]
    void store_prior(petsc::Unknowns u_previous, double p_previous)
    {
        if (!u_previous) {
            return;
        }
        if (!u_prior_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_previous, u_prior_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(u_previous, u_prior_));
        time_prior_ = p_previous;
        has_prior_ = true;
    }

    /// Tangent predictor: u = u_n + Δu with K_T(u_n) Δu = −R(u_n), R at the current f_ext.
    ///
    /// The residual and the tangent are evaluated through the SNES callbacks, so the terms of
    /// the model act and the materials see u_n as a trial state; the linear solve uses the linear part of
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
    bool predict_tangent(petsc::Unknowns current_state, const profile_type& profile, bool primary)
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
            FALL_N_PETSC_CHECK(KSPCreate(
                PetscObjectComm(reinterpret_cast<PetscObject>(snes_.get())), ksp_pred_.ptr()));
        }

        FALL_N_PETSC_CHECK(VecCopy(current_state, u_));
        FALL_N_PETSC_CHECK(SNESComputeFunction(snes_.get(), u_, r_pred_));

        PetscReal norm = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(r_pred_, NORM_2, &norm));
        // A state outside a material's domain comes back as a SNES domain
        // error, which leaves a residual that is not finite: no predictor.
        if (!(norm > 0.0) || !std::isfinite(static_cast<double>(norm))) {
            return false;
        }

        FALL_N_PETSC_CHECK(SNESComputeJacobian(snes_.get(), u_, K_.get(), K_.get()));
        const char* snes_prefix{nullptr};
        FALL_N_PETSC_CHECK(SNESGetOptionsPrefix(snes_.get(), &snes_prefix));
        const std::string predictor_prefix =
            std::string{snes_prefix != nullptr ? snes_prefix : ""} +
            std::string{solve::predictor_options_prefix};
        solve::detail::write_linear_profile(ksp_pred_.get(), profile, predictor_prefix);
        if (primary) {
            solve::detail::apply_user_options(ksp_pred_.get());
        }
        FALL_N_PETSC_CHECK(KSPSetOperators(ksp_pred_.get(), K_.get(), K_.get()));

        // du_lin_ = −R(u_n) is the right-hand side; the solution Δu goes into r_pred_.
        FALL_N_PETSC_CHECK(VecCopy(r_pred_, du_lin_));
        FALL_N_PETSC_CHECK(VecScale(du_lin_, -1.0));
        FALL_N_PETSC_CHECK(VecSet(r_pred_, 0.0));
        FALL_N_PETSC_CHECK(KSPSolve(ksp_pred_.get(), du_lin_, r_pred_));

        KSPConvergedReason ksp_reason{KSP_CONVERGED_ITERATING};
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp_pred_.get(), &ksp_reason));
        if (ksp_reason <= 0) {
            FALL_N_PETSC_CHECK(VecCopy(current_state, u_));
            return false;
        }

        PetscReal correction_norm = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(r_pred_, NORM_2, &correction_norm));
        if (!(correction_norm > 0.0)) {
            FALL_N_PETSC_CHECK(VecCopy(current_state, u_));
            return false;
        }

        FALL_N_PETSC_CHECK(VecAXPY(u_, 1.0, r_pred_));
        return true;
    }

    /// Sets the initial guess u of an attempt over [p_current, p_target].
    ///
    /// The guess is u_n or the prediction that predictor() selects (solve::Predictor).
    ///
    /// The secant prediction is u = u_n + s (u_n − u_prior) with
    /// s = min(clamp((p_target − p_n)/(p_n − p_prior), 0, max_scale), max_increment_ratio)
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
    bool predict(petsc::Unknowns current_state,
                 double p_current,
                 double p_target,
                 int bisection_level,
                 const profile_type& profile,
                 bool primary)
    {
        FALL_N_PETSC_CHECK(VecCopy(current_state, u_));

        if (predictor_.kind == predictor_type::none) {
            return false;
        }

        if (predictor_.kind == predictor_type::tangent) {
            if (predictor_.skip_bisection && bisection_level > 0) {
                return false;
            }
            return predict_tangent(current_state, profile, primary);
        }

        if (predictor_.kind == predictor_type::secant_tangent && !has_prior_) {
            if (predictor_.skip_bisection && bisection_level > 0) {
                return false;
            }
            return predict_tangent(current_state, profile, primary);
        }

        if (!has_prior_) {
            return false;
        }

        if (predictor_.skip_bisection && bisection_level > 0) {
            return false;
        }

        if (predictor_.kind == predictor_type::adaptive_secant && predictor_.skip_cutback &&
            (prior_report_.num_failures > 0 || prior_report_.bisection_depth > 0)) {
            return false;
        }

        const double prior_increment = p_current - time_prior_;
        const double target_increment = p_target - p_current;
        if (prior_increment <= 1.0e-14 || target_increment <= 1.0e-14) {
            return false;
        }

        if (predictor_.kind == predictor_type::adaptive_secant) {
            const auto n_substeps = std::max(prior_report_.num_substeps, 1);
            const auto mean_iter =
                static_cast<double>(prior_report_.num_iter) / static_cast<double>(n_substeps);
            if (mean_iter > static_cast<double>(predictor_.hard_iter)) {
                return false;
            }
        }

        double scale = target_increment / prior_increment;
        scale = std::clamp(scale, 0.0, std::max(0.0, predictor_.max_scale));
        scale = std::min(scale, predictor_.max_increment_ratio);

        if (!(scale > 0.0)) {
            return false;
        }

        if (!du_pred_) {
            FALL_N_PETSC_CHECK(VecDuplicate(current_state, du_pred_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(current_state, du_pred_));
        FALL_N_PETSC_CHECK(VecAXPY(du_pred_, -1.0, u_prior_));

        PetscReal du_norm = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(du_pred_, NORM_2, &du_norm));
        if (!(du_norm > 0.0)) {
            return false;
        }

        FALL_N_PETSC_CHECK(VecAXPY(u_, scale, du_pred_));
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
    void adapt_time_step(double final_substep_size, bool used_cutback)
    {
        if (!step_sizing_) {
            return;
        }
        const solve::StepSizing& adaptive = *step_sizing_;

        const auto n_substeps = std::max(report_.num_substeps, 1);
        const auto mean_iter =
            static_cast<double>(report_.num_iter) / static_cast<double>(n_substeps);

        if (used_cutback || report_.bisection_depth > 0 ||
            mean_iter >= static_cast<double>(adaptive.hard_iter)) {
            dt_ = clamp_time_step(final_substep_size);
            easy_streak_ = 0;
            return;
        }

        if (mean_iter <= static_cast<double>(adaptive.easy_iter)) {
            ++easy_streak_;
            if (easy_streak_ >= std::max(adaptive.easy_steps, 1)) {
                dt_ = clamp_time_step(std::max(dt_, final_substep_size) * adaptive.grow_factor);
                easy_streak_ = 0;
                return;
            }
        } else {
            easy_streak_ = 0;
        }

        dt_ = clamp_time_step(std::max(dt_, final_substep_size));
    }

    /// Profiles to try: profiles_, or the default list when it is empty.
    [[nodiscard]] const std::vector<profile_type>& active_profiles() const noexcept
    {
        return solve::detail::active_profiles(profiles_);
    }

    /// Writes a profile into the SNES (solve::Profile::write) and, when it is
    /// the primary, the PETSc options on top of it (solve::detail::apply_user_options). An
    /// algebraic multigrid gets the rigid motions of the model (solve::detail::prepare_multigrid).
    ///
    /// \param profile  profile of the attempt
    /// \param primary  profile is the first of the list; a fallback gets no options on top
    void apply_solve_profile_(const profile_type& profile, bool primary)
    {
        profile.write(snes_.get());
        if (primary) {
            solve::detail::apply_user_options(snes_.get());
        }
        KSP ksp{nullptr};
        FALL_N_PETSC_CHECK(SNESGetKSP(snes_.get(), &ksp));
        solve::detail::prepare_multigrid(std::as_const(*model_), ksp, K_.get());
    }

    /// Records one attempt in report_ (solve::detail::record_attempt).
    ///
    /// \param profile     profile of the attempt
    /// \param reason      SNES reason at the end of the attempt
    /// \param norm        ‖R‖₂ at the end of the attempt, units of R
    /// \param acceptance  verdict of solve::Profile::assess
    void record_attempt(const profile_type& profile,
                        SNESConvergedReason reason,
                        double norm,
                        const solve::Acceptance& acceptance)
    {
        solve::detail::record_attempt(snes_.get(), report_, profile, reason, norm, acceptance);
    }

    /// Context that SNES passes to FormResidual and FormJacobian; setup() fills it.
    ///
    /// SNES keeps its address, which is why the analysis cannot be copied or moved.
    struct Context {
        ModelType* model; ///< model being solved; not owned
    } ctx_{};             ///< context of the SNES callbacks

    /// SNES residual callback: R(u) = f_int(u) − f_ext into R_out (assemble_residual_).
    ///
    /// The body runs inside petsc::guard, so no exception unwinds through PETSc. A trial state
    /// outside a material's domain (DomainError) is reported to SNES as a function domain
    /// error, so the line search shortens the step or SNESSolve stops with
    /// SNES_DIVERGED_FUNCTION_DOMAIN. Called with snes == nullptr (from assemble_residual), the
    /// DomainError is kept, and the FALL_N_PETSC_CHECK of the caller raises it.
    ///
    /// \param snes      solver that receives a domain error; null when called directly
    /// \param u_global  unknown u on the free degrees of freedom; not owned
    /// \param R_out     residual, with the layout of u; not owned
    /// \param ctx_ptr   the Context of this analysis
    /// \return PETSC_SUCCESS, or PETSC_ERR_LIB when the body threw anything else
    static PetscErrorCode FormResidual(SNES snes, Vec u_global, Vec R_out, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, [&] {
            assemble_residual_(static_cast<Context*>(ctx_ptr), petsc::Unknowns{u_global},
                               petsc::Unknowns{R_out});
        });
        PetscFunctionReturn(status);
    }

    /// Assembles R(u) = f_int(u) − f_ext into R_out, with f_ext = λ f_ref of the model.
    ///
    /// The model writes it (Model::assemble_residual): u becomes its trial displacement, the
    /// elements and the terms add their forces at it, and the external force of its trial
    /// load factor is subtracted.
    ///
    /// \throws DomainError or any other exception of an element or a term, and
    ///         petsc::Error when a PETSc call fails
    static void assemble_residual_(Context* ctx, petsc::Unknowns u_global, petsc::Unknowns R_out)
    {
        ctx->model->assemble_residual(u_global, R_out);
    }

    /// SNES Jacobian callback: K_T(u) into J_mat (assemble_jacobian_).
    ///
    /// The body runs inside petsc::guard. A DomainError is reported to SNES as a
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
    static PetscErrorCode FormJacobian(SNES snes, Vec u_global, Mat J_mat, Mat P_mat, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(snes, J_mat, P_mat, [&] {
            assemble_jacobian_(static_cast<Context*>(ctx_ptr), petsc::Unknowns{u_global}, J_mat);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles the tangent stiffness K_T(u) = ∂R/∂u into J_mat.
    ///
    /// The model writes it (Model::assemble_K_T): the matrix is zeroed, the elements and the
    /// terms add their tangents, and it is assembled (MAT_FINAL_ASSEMBLY). Each element builds
    /// its K_T,e from the material tangent D of its points (the elastic D of a law without
    /// internal variables, the algorithmic consistent tangent of any other)
    /// [SimoTaylor1985_ConsistentTangent].
    ///
    /// \throws DomainError or any other exception of an element or a term, and
    ///         petsc::Error when a PETSc call fails
    static void assemble_jacobian_(Context* ctx, petsc::Unknowns u_global, Mat J_mat)
    {
        ctx->model->assemble_K_T(u_global, J_mat);
    }

    /// Commits the solution u in the model: the history of the elements and of the terms and
    /// the displacement are accepted together (Model::commit).
    void commit_materials() { model_->commit(u_); }

    /// Hands the solution u of an accepted step to the model: committed when the commit rule is
    /// automatic, and left as its trial displacement when the rule is manual (Model::set_trial).
    void hand_over()
    {
        if (commit_rule_) {
            commit_materials();
        } else {
            model_->set_trial(u_);
        }
    }

public:
    /// Model that the analysis solves.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// Model that the analysis solves, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// Chooses whether accepted steps commit the material state.
    ///
    /// \param rule  solve::CommitRule::automatic (the default): every accepted step commits the
    ///              material state of every element.
    ///              solve::CommitRule::manual: an accepted step leaves its solution as the
    ///              trial displacement of the model, the trial state stays uncommitted, and
    ///              the caller commits with commit(). As every attempt of the incremental
    ///              path first reverts the trial state, the sub-increments of a requested
    ///              step are then not committed between one another, and the material
    ///              update of the step spans it whole from the last committed state. The
    ///              rule does not silence the step callback nor the observer:
    ///              set_notifications does.
    void set_commit_rule(solve::CommitRule rule)
    {
        commit_rule_ = (rule == solve::CommitRule::automatic);
    }
    /// Who commits the material state of an accepted step; see set_commit_rule.
    [[nodiscard]] solve::CommitRule commit_rule() const noexcept
    {
        return commit_rule_ ? solve::CommitRule::automatic : solve::CommitRule::manual;
    }

    /// Chooses whether an accepted step calls the step callback and the observer's on_step
    /// (solve::Notification::on, the default); on_start and on_end of solve_incremental are
    /// not affected. A caller that keeps steps as trial states, such as fe2::Analysis,
    /// switches them off until it commits.
    void set_notifications(solve::Notification notification)
    {
        notify_ = (notification == solve::Notification::on);
    }

    /// Commits the trial state of the materials at u; the commit of solve::CommitRule::manual.
    void commit() { commit_materials(); }

    /// Copy of the state of the analysis and of its model (see Checkpoint for what it holds).
    ///
    /// \return owned copies, independent of the analysis once the call returns
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint{.model = model_->checkpoint()};

        if (u_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_, checkpoint.displacement.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(u_, checkpoint.displacement));
        }

        if (has_prior_ && u_prior_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_prior_, checkpoint.prior_displacement.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(u_prior_, checkpoint.prior_displacement));
        }

        checkpoint.time = time_;
        checkpoint.prior_time = time_prior_;
        checkpoint.num_steps = step_;
        checkpoint.time_step = dt_;
        checkpoint.max_bisections = max_bisections_;
        checkpoint.active = active_;
        checkpoint.has_prior = has_prior_;
        checkpoint.prior_report = prior_report_;
        checkpoint.first_step = dt0_;
        checkpoint.easy_streak = easy_streak_;
        return checkpoint;
    }

    /// Puts back a state made by checkpoint().
    ///
    /// It sets the analysis up if needed, reverts the trial state of the materials, copies
    /// the vectors of the checkpoint (each one that exists on both sides), restores the step
    /// counters, Δp, the secant history and the previous report, and finally the model
    /// (Model::restore). The configuration is kept.
    ///
    /// \param checkpoint  copy taken from this analysis, or from one on the same model layout
    ///                    (not checked)
    void restore(const checkpoint_type& checkpoint)
    {
        setup();
        model_->revert();

        if (checkpoint.displacement && u_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.displacement, u_));
        }

        time_ = checkpoint.time;
        time_prior_ = checkpoint.prior_time;
        step_ = checkpoint.num_steps;
        dt_ = checkpoint.time_step;
        max_bisections_ = checkpoint.max_bisections;
        active_ = checkpoint.active;
        has_prior_ = checkpoint.has_prior;
        prior_report_ = checkpoint.prior_report;
        u_prior_ = petsc::OwnedUnknowns{};
        if (checkpoint.prior_displacement) {
            FALL_N_PETSC_CHECK(VecDuplicate(checkpoint.prior_displacement, u_prior_.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.prior_displacement, u_prior_));
        }
        model_->restore(checkpoint.model);
    }

    /// Writes a restart file at the accepted steps of the incremental path, from which another run
    /// of the program goes on with resume().
    ///
    /// The checkpoints with which the analysis undoes a step stay in memory, with the file or
    /// without it. The file takes the place of the one of the write before only when it is
    /// complete, so a cut during a write leaves that one. It is written after the callbacks of the
    /// step, and only under solve::CommitRule::automatic.
    ///
    /// \code
    /// analysis.set_restart({.path = "pushover.ckpt", .every = 10});
    /// analysis.solve_incremental({.count = 200});
    /// \endcode
    ///
    /// \param options  path, and steps between two writes
    /// \throws fall_n::Error of kind usage when the path is empty, or when a law, a criterion, an
    ///         element or a term of the problem has a state without a form as bytes
    ///         (mat::Archivable, elem::StateListing), with its name
    void set_restart(solve::RestartOptions options)
        requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
    {
        restart_.set(std::move(options), solve::detail::comm_of(std::as_const(*model_)),
                     std::as_const(*model_).checkpoint().unwritable_type());
    }

    /// Goes on with the run of a restart file under load control, with solve::LoadControl.
    ///
    /// \param path  path given to set_restart in the run that wrote the file
    void resume(const std::string& path)
        requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
    {
        resume(path, solve::LoadControl{});
    }

    /// Goes on with the run of a restart file (set_restart).
    ///
    /// The program builds the same model and analysis as the one that wrote the file, and calls
    /// resume in place of begin_incremental. The path then goes on with step, step_until or
    /// step_n, and has the same bits as without the stop. On several ranks it differs by rounding,
    /// as any two runs do, when MUMPS factorizes:
    ///
    /// \code
    /// analysis.resume("pushover.ckpt");
    /// analysis.step_until(1.0);
    /// \endcode
    ///
    /// The file holds the state and not the configuration, nor the control law, which are those of
    /// this program.
    ///
    /// \tparam CS    control law modeling solve::Control<CS, ModelType> (checked)
    /// \param path    path given to set_restart in the run that wrote the file
    /// \param scheme  control law of that run, moved into the analysis
    /// \throws fall_n::Error of kind io when the file cannot be read, was cut, or is of another
    ///         analysis or problem
    template <typename CS>
        requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
    void resume(const std::string& path, CS scheme)
    {
        begin_incremental({.count = 1, .max_bisections = max_bisections_}, std::move(scheme));
        const Checkpoint kept = solve::detail::restore_run(
            *this, solve::detail::comm_of(std::as_const(*model_)), restart_kind, path);
        dt0_ = kept.first_step;
        easy_streak_ = kept.easy_streak;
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
    void set_failure_callback(FailureCallback cb) { failure_callback_ = std::move(cb); }

    /// Sets an observer of the incremental path.
    ///
    /// on_start and on_end run around solve_incremental, and on_step after every accepted
    /// step when commit_rule() is true.
    ///
    /// \tparam Obs  type with on_start(const ModelType&), on_step(const solve::StepEvent&,
    ///              const ModelType&) and on_end(const ModelType&), such as solve::Observers
    ///              or solve::ObserverList (checked at compile time)
    /// \param obs   observer, kept by reference; it must outlive the analysis or the next
    ///              set_observer call (not checked)
    template <typename Obs>
    void set_observer(Obs& obs)
    {
        observer_ = solve::detail::make_callbacks<ModelType>(obs);
    }

    /// Sets the observer callbacks directly; each of the three may be empty.
    void set_observer(solve::detail::Callbacks<ModelType> cb) { observer_ = std::move(cb); }

    /// Raw SNES handle, not owned by the caller.
    ///
    /// Exposed for tests that inspect the solver object itself, for example its communicator.
    SNES snes() const noexcept { return snes_.get(); }

    /// SNES reason of the last SNESSolve (positive: converged). The PETSc call is not checked.
    SNESConvergedReason converged_reason() const
    {
        SNESConvergedReason reason;
        FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes_, &reason));
        return reason;
    }

    /// SNES iterations of the last SNESSolve, of one attempt only.
    ///
    /// solve::StepReport::num_iter sums the accepted sub-increments instead. The PETSc call is
    /// not checked.
    PetscInt num_iter() const
    {
        PetscInt its;
        FALL_N_PETSC_CHECK(SNESGetIterationNumber(snes_, &its));
        return its;
    }

    /// ‖R‖₂ of the residual vector that SNES holds, R at its last iterate, in the units of R.
    ///
    /// \return 0 before setup(); the PETSc calls are not checked
    double residual_norm() const
    {
        if (!snes_ || !r_) {
            return 0.0;
        }
        PetscReal norm = 0.0;
        Vec residual = nullptr;
        FALL_N_PETSC_CHECK(SNESGetFunction(snes_, &residual, nullptr, nullptr));
        if (!residual) {
            residual = r_;
        }
        if (residual) {
            FALL_N_PETSC_CHECK(VecNorm(residual, NORM_2, &norm));
        }
        return static_cast<double>(norm);
    }

    /// Borrowed handle of the unknown u, the global vector that SNES updates.
    ///
    /// Continuation kernels outside SNES seed their own algebra from it. The handle is not
    /// owned and stays valid while the analysis lives. It sets the analysis up if needed.
    [[nodiscard]] petsc::Unknowns solution()
    {
        setup();
        return u_;
    }

    /// Borrowed handle of the tangent K_T that SNES fills and solves with.
    [[nodiscard]] Mat K_T()
    {
        setup();
        return K_.get();
    }

    /// Owned copy of the unknown u.
    [[nodiscard]] petsc::OwnedUnknowns copy_solution()
    {
        setup();
        petsc::OwnedUnknowns out = petsc::duplicate(u_);
        FALL_N_PETSC_CHECK(VecCopy(u_, out));
        return out;
    }

    /// Owned global vector with the layout of u, zero.
    [[nodiscard]] petsc::OwnedUnknowns make_vector()
    {
        setup();
        petsc::OwnedUnknowns out = petsc::duplicate(u_);
        FALL_N_PETSC_CHECK(VecSet(out, 0.0));
        return out;
    }

    /// Owned matrix with the layout of K_T (Model::make_matrix), not assembled.
    ///
    /// It accepts nonzeros outside its preallocation.
    [[nodiscard]] petsc::OwnedMat make_K_T()
    {
        setup();
        return model_->make_matrix();
    }

    /// Replaces u and leaves it as the trial displacement of the model, without commit.
    ///
    /// For an external continuation kernel that wants the model to show a correction it has
    /// not accepted yet.
    ///
    /// \param source  global vector with the layout of u; not owned
    void set_solution(petsc::Unknowns source)
    {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(source, u_));
        model_->set_trial(u_);
    }

    /// Applies the control law of begin_incremental at a trial p.
    ///
    /// The load factor and the prescribed values of the model take their values at p.
    ///
    /// time() does not change, nothing is committed and SNESSolve is not called. The law is
    /// the same absolute law the SNES path applies, so a kernel that calls this sees exactly
    /// the loads and imposed displacements of the incremental path.
    ///
    /// \param p  control parameter [-]
    /// \throws fall_n::Error of kind usage when begin_incremental has not run (checked)
    void apply_control(double p)
    {
        setup();
        if (!active_ || !apply_fn_) {
            throw Error{ErrorKind::usage, "fall_n::NonlinearAnalysis::apply_control: "
                                          "requires begin_incremental(...) first"};
        }
        apply_fn_(p, model_);
    }

    /// Evaluates R(u) = f_int(u) − f_ext with the assembly that SNES uses.
    ///
    /// The load factor and the prescribed values are those that apply_control left. Nothing is
    /// committed: a kernel that tries states checkpoints and restores around the ones it
    /// rejects, as the incremental path does.
    ///
    /// \param u_global      unknown with the layout of u; not owned
    /// \param residual_out  residual, same layout; not owned
    /// \throws DomainError for a trial state outside a material's domain, which the
    ///         continuation kernels treat as a failed step; petsc::Error when PETSc fails
    void assemble_residual(petsc::Unknowns u_global, petsc::Unknowns residual_out)
    {
        setup();
        FALL_N_PETSC_CHECK(FormResidual(nullptr, u_global, residual_out, &ctx_));
    }

    /// Evaluates K_T(u) with the assembly that SNES uses.
    ///
    /// \param u_global     unknown with the layout of u; not owned
    /// \param tangent_out  matrix with the layout of K_T (make_K_T); not owned
    /// \throws DomainError as assemble_residual does; petsc::Error when PETSc fails
    void assemble_K_T(petsc::Unknowns u_global, Mat tangent_out)
    {
        setup();
        FALL_N_PETSC_CHECK(FormJacobian(nullptr, u_global, tangent_out, tangent_out, &ctx_));
    }

    /// Reverts the trial state of the materials to the last committed one.
    ///
    /// For external continuation kernels; the incremental path takes the same step after a
    /// failed attempt.
    void revert() { model_->revert(); }

    /// Accepts a solution that an external kernel computed, as the end of one step at p.
    ///
    /// The seam of the continuation kernels that reuse this assembly without SNESSolve:
    /// solve::RegularizedNewton and the energy minimizer call it through their adapters. It
    /// copies the solution into u, commits it in the model when commit_rule() is true and
    /// leaves it as its trial displacement otherwise, sets time() to accepted_p, counts one step, stores report
    /// as report() and as the previous report, and calls the step callbacks (when
    /// commit_rule() is true).
    ///
    /// Known limitation: it checks neither the residual of accepted_solution nor
    /// report.converged, and it sets converged to true. The regularized Newton
    /// continuation also calls it for a state whose residual is only below its acceptance
    /// floor (RegularizedOptions::accept_atol) and did not meet its convergence tolerances;
    /// that state is committed and reported as converged. The secant history of the
    /// predictor and the increment Δp do not change.
    ///
    /// \param accepted_solution  global vector with the layout of u; not owned
    /// \param accepted_p         control parameter of the solution [-]
    /// \param report             report of the kernel; time_target, last.p_target,
    ///                           num_substeps (at least 1) and converged are overwritten
    /// \pre the control law was applied at accepted_p (apply_control), so the load factor and
    ///      the prescribed values match the solution (not checked)
    void accept(petsc::Unknowns accepted_solution, double accepted_p, solve::StepReport report = {})
    {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(accepted_solution, u_));
        hand_over();
        time_ = accepted_p;
        ++step_;
        report.time_target = accepted_p;
        report.last.p_target = accepted_p;
        report.num_substeps = std::max(report.num_substeps, 1);
        report.converged = true;
        report_ = report;
        prior_report_ = report;
        notify_step();
    }

    /// Sets the model up (Model::setup, which does nothing when it has run), creates the
    /// vectors and the matrix and registers the SNES callbacks.
    ///
    /// It runs once; each further call returns at once. Every public operation that needs the
    /// vectors calls it. The external force is of the model: λ f_ref, formed from
    /// Model::loads() when a control law sets the load factor.
    void setup()
    {
        if (is_setup_)
            return;

        solve::detail::prepare(*model_);
        solve::detail::require_capabilities(
            *model_, "NonlinearAnalysis", {solve::Capability::checkpoint, solve::Capability::load});

        u_ = model_->make_vector();
        r_ = model_->make_vector();
        K_ = model_->make_matrix();

        FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
        FALL_N_PETSC_CHECK(VecSet(r_, 0.0));

        ctx_ = {model_};

        FALL_N_PETSC_CHECK(SNESSetFunction(snes_, r_, FormResidual, &ctx_));
        FALL_N_PETSC_CHECK(SNESSetJacobian(snes_, K_, K_, FormJacobian, &ctx_));

        is_setup_ = true;
    }

    /// Report of the last solve(), requested step or accept().
    [[nodiscard]] const solve::StepReport& report() const noexcept { return report_; }

    /// Sets the solver profiles, tried in this order; an empty list selects the default.
    ///
    /// The default is Newton with backtracking line search and a direct LU solve. The first
    /// profile is the primary, which the PETSc options override; the others are fallbacks,
    /// which they do not (see the class description).
    void set_profiles(std::vector<profile_type> profiles) { profiles_ = std::move(profiles); }

    /// Solver profiles as set; empty when the default list is in use.
    [[nodiscard]] const std::vector<profile_type>& profiles() const noexcept { return profiles_; }

    /// Sets the predictor of the incremental path (solve::PredictorOptions).
    void set_predictor(predictor_options_type options) { predictor_ = options; }

    /// Predictor settings of the incremental path.
    [[nodiscard]] const predictor_options_type& predictor() const noexcept { return predictor_; }

    /// Timer of the stages "setup", "solve" and "commit" of solve().
    ///
    /// The incremental path does not time.
    const util::Timer& timer() const { return timer_; }
    /// Timer of the stages of solve(), writable.
    util::Timer& timer() { return timer_; }

    /// Solves R(u) = 0 for the whole load in one step, starting from u = 0.
    ///
    /// The profiles are tried in order until one attempt is accepted, the first with the PETSc
    /// options on top (see the class description). The first starts from
    /// u = 0, and each following one starts from the iterate where the previous one stopped,
    /// without reverting the material trial state in between. An accepted attempt commits the
    /// solution in the model (or leaves it as its trial displacement, with commit_rule()
    /// false). When every profile fails, the trial state of the model is reverted, so the
    /// model shows its last committed state, and u keeps the last SNES iterate. time(), num_steps(), the callbacks and
    /// the observer are not involved. Without an incremental run the whole load of the model is
    /// applied (load factor 1). After begin_incremental the load factor is used as the control
    /// law left it.
    ///
    /// \return true when an attempt was accepted, also by the small-residual rule (see
    ///         report().by_residual); false otherwise
    bool solve()
    {
        timer_.start("setup");
        setup();
        timer_.stop("setup");

        report_ = solve::StepReport{};
        FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
        // Without a control law the whole load of the model is applied.
        if (!active_) {
            solve::detail::load_every_case(*model_, 1.0);
        }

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
            acceptance = profile.assess(reason, norm);
            record_attempt(profile, reason, norm, acceptance);
            if (acceptance.accepted) {
                break;
            }
        }
        timer_.stop("solve");

        if (acceptance.accepted) {
            // Accepted (converged, or by the small-residual rule): commit
            timer_.start("commit");
            hand_over();
            timer_.stop("commit");
            report_.converged = true;
            if (acceptance.by_residual) {
                trace(util::Level::info,
                      "solve() accepted small-residual "
                      "policy (reason={}, ||F||={:.6e} <= {:.6e})",
                      static_cast<int>(reason), norm, acceptance.residual_limit);
            }
            return true;
        }

        // Every profile failed: revert the material state, commit nothing
        model_->revert();
        trace(util::Level::warning, "solve() DIVERGED (reason={})", static_cast<int>(reason));
        return false;
    }

    /// Incremental solve under load control, with solve::LoadControl.
    ///
    /// \param steps  requested steps and bisection levels
    /// \return true when every requested step was accepted
    bool solve_incremental(solve::Steps steps)
    {
        return solve_incremental(steps, solve::LoadControl{});
    }

    /// Incremental solve of p from 0 to 1 in num_steps requested steps under a control law.
    ///
    /// It calls begin_incremental with start, then the observer's on_start, then advances to
    /// p_k = k / num_steps for k = 1, …, num_steps, and calls on_end. At each p the law sets
    /// the load factor and the prescribed values, and SNES solves R(u) = 0 from the previous accepted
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
    /// \param start   displacement at p = 0, as in begin_incremental; solve::Start::zero by
    ///                default
    /// \return true when every requested step was accepted
    template <typename CS>
    bool solve_incremental(solve::Steps steps, CS scheme, solve::Start start = solve::Start::zero)
    {
        static_assert(solve::Control<CS, ModelType>,
                      "CS must satisfy solve::Control<CS, ModelType>");

        const int num_steps = steps.count;
        const int max_bisections = steps.max_bisections;
        begin_incremental(steps, std::move(scheme), start);
        bool all_ok = true;

        trace(util::Level::info, "Incremental solve: {} steps, max bisection depth = {}", num_steps,
              max_bisections);

        if (observer_.on_start)
            observer_.on_start(*model_);

        for (int step = 1; step <= num_steps; ++step) {
            const double p_target = static_cast<double>(step) / num_steps;

            trace(util::Level::info, "Step {}/{}: p = {:.4f} → {:.4f}", step, num_steps, time_,
                  p_target);

            report_ = solve::StepReport{
                .time_start = time_,
                .time_target = p_target,
            };

            if (!advance(p_target)) {
                all_ok = false;
                trace(util::Level::warning,
                      "ABORT at step {}/{} (p={:.4f}) — "
                      "bisection exhausted after {} levels",
                      step, num_steps, p_target, max_bisections);
                break;
            }
        }

        trace(util::Level::info, "Incremental solve {} at p = {:.4f}",
              all_ok ? "COMPLETED" : "ABORTED", time_);

        if (observer_.on_end)
            observer_.on_end(*model_);

        return all_ok;
    }

private:
    /// Advances from p_current to p_target through the profile list, bisecting on failure.
    ///
    /// For each profile: revert the trial state, apply the control law at p_target, set the
    /// initial guess (predict), write the profile (with the PETSc options on top for the
    /// primary, see the class description), run SNESSolve, record the attempt. The first
    /// accepted attempt commits (or leaves the solution as the trial displacement of the
    /// model, with commit_rule() false), stores the secant history and adds its iterations to
    /// the report. When all fail: the failed iterate becomes the trial displacement of the
    /// model for the failure callback; then u, the trial state and the control law
    /// return to p_current. With budget left, [p_current, p_target] is split at its midpoint
    /// and each half is advanced with one level less; a failed first half stops the recursion.
    /// The halves already accepted stay committed; advance undoes them on failure.
    ///
    /// \param p_current        start of the interval; the analysis is at this p [-]
    /// \param p_target         end of the interval [-]
    /// \param bisections_left  bisection levels still allowed
    /// \param bisection_level  depth of this call; 0 for a whole sub-increment
    /// \return true when the whole interval was accepted
    bool
    bisect_step(double p_current, double p_target, int bisections_left, int bisection_level = 0)
    {
        report_.last.p_start = p_current;
        report_.last.p_target = p_target;

        petsc::OwnedUnknowns U_snap{};
        FALL_N_PETSC_CHECK(VecDuplicate(u_, U_snap.ptr()));
        FALL_N_PETSC_CHECK(VecCopy(u_, U_snap));

        SNESConvergedReason reason{SNES_CONVERGED_ITERATING};
        PetscInt its{0};
        double norm = 0.0;

        const auto& profiles = active_profiles();
        for (const auto& profile : profiles) {
            const bool primary = &profile == &profiles.front();
            model_->revert();
            apply_fn_(p_target, model_);
            const bool used_predictor =
                predict(U_snap, p_current, p_target, bisection_level, profile, primary);
            apply_solve_profile_(profile, primary);

            trace(util::Level::debug, "trying solver profile '{}' at p={:.6f} ({} guess)",
                  profile.label, p_target, used_predictor ? "predicted" : "current-state");

            FALL_N_PETSC_CHECK(SNESSolve(snes_, nullptr, u_));

            FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes_, &reason));
            FALL_N_PETSC_CHECK(SNESGetIterationNumber(snes_, &its));
            norm = residual_norm();
            const auto acceptance = profile.assess(reason, norm);
            record_attempt(profile, reason, norm, acceptance);
            report_.bisection_depth = std::max(report_.bisection_depth, bisection_level);

            if (acceptance.accepted) {
                hand_over();
                store_prior(U_snap, p_current);
                report_.num_substeps += 1;
                report_.num_iter += static_cast<int>(its);
                report_.converged = true;
                trace(util::Level::debug,
                      "p={:.6f}  converged  (profile={}, reason={}, {} iterations{})", p_target,
                      profile.label, static_cast<int>(reason), static_cast<int>(its),
                      acceptance.by_residual ? ", accepted-by-small-residual-policy" : "");
                return true;
            }
        }

        // Leave the failed iterate as the trial displacement of the model before the rollback,
        // so that the failure callback can inspect the section and fiber state that exhausted
        // this sub-increment through Model::trial_displacement().
        model_->set_trial(u_);
        if (failure_callback_) {
            failure_callback_(*model_, report_);
        }

        FALL_N_PETSC_CHECK(VecCopy(U_snap, u_));
        model_->revert();

        // The control and the trial displacement go back to the start of the sub-increment.
        apply_fn_(p_current, model_);
        model_->set_trial(u_);

        trace(util::Level::info, "p={:.6f}  DIVERGED   (profile={}, reason={}, {} iterations)",
              p_target, report_.last.profile.label, static_cast<int>(reason),
              static_cast<int>(its));
        report_.num_failures += 1;
        report_.converged = false;

        if (bisections_left <= 0) {
            trace(util::Level::info, "No bisection budget remaining at p={:.6f}.", p_target);
            return false;
        }

        double p_mid = 0.5 * (p_current + p_target);

        trace(util::Level::info,
              "Bisecting: p = {:.6f} → {:.6f} → {:.6f}  "
              "(depth remaining: {})",
              p_current, p_mid, p_target, bisections_left - 1);

        if (!bisect_step(p_current, p_mid, bisections_left - 1, bisection_level + 1))
            return false;

        if (!bisect_step(p_mid, p_target, bisections_left - 1, bisection_level + 1))
            return false;

        return true;
    }

    /// Calls the step callback and the observer's on_step, when the notifications are on, and
    /// writes the restart file when the step is one of those to write.
    ///
    /// They receive the step count, p and u.
    void notify_step()
    {
        if (notify_ && step_callback_) {
            step_callback_(step_, time_, *model_);
        }
        if (notify_ && observer_.on_step) {
            solve::StepEvent ev{static_cast<PetscInt>(step_), time_, u_, {}};
            observer_.on_step(ev, *model_);
        }
        if constexpr (solve::StateArchiving<NonlinearAnalysis>) {
            if (commit_rule_) {
                restart_.write(*this, solve::detail::comm_of(std::as_const(*model_)), restart_kind,
                               step_);
            }
        }
    }

    /// Advances one requested step, from time() to requested_target clamped to [time(), 1].
    ///
    /// It takes a checkpoint first. Without an adaptive increment the whole interval goes to
    /// bisect_step. With one, it advances in sub-increments of the clamped Δp and, when one
    /// fails, retries it with its size times cut_factor (at most max_cuts times, never below
    /// min_time_step, and only while the clamped size still shrinks). A step that still
    /// fails is undone as a whole (restore) and reported not converged. A step that succeeds
    /// counts one step, adapts Δp (adapt_time_step), becomes the previous report and calls the
    /// step callbacks.
    ///
    /// \param requested_target  p to reach [-]
    /// \return true when the step was accepted; false when it failed or when the clamped
    ///         target is not more than 1e-14 past time()
    bool advance(double requested_target)
    {
        constexpr double tol = 1.0e-14;

        const double outer_target = std::clamp(requested_target, time_, 1.0);
        if (outer_target <= time_ + tol) {
            return false;
        }

        const auto outer_checkpoint = checkpoint();
        double local_increment = outer_target - time_;
        if (step_sizing_) {
            local_increment =
                std::min(clamp_time_step(std::max(dt_, min_time_step())), local_increment);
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

            if (!step_sizing_ || cutbacks_used >= step_sizing_->max_cuts) {
                restore(outer_checkpoint);
                report_.converged = false;
                return false;
            }

            const double next_increment =
                clamp_time_step(local_increment * step_sizing_->cut_factor);
            if (next_increment >= local_increment - tol || next_increment < min_time_step() - tol) {
                restore(outer_checkpoint);
                report_.converged = false;
                return false;
            }

            used_cutback = true;
            ++cutbacks_used;
            trace(util::Level::info,
                  "Requested-step cutback: Δp = {:.6f} → {:.6f}  "
                  "(remaining to target: {:.6f}, cutback {}/{})",
                  local_increment, next_increment, outer_target - time_, cutbacks_used,
                  step_sizing_->max_cuts);
            local_increment = next_increment;
        }

        ++step_;
        adapt_time_step(local_increment, used_cutback);
        prior_report_ = report_;
        notify_step();
        return true;
    }

public:
    /// Starts the incremental path under load control, with solve::LoadControl.
    ///
    /// \param steps  requested steps and bisection levels of the run
    void begin_incremental(solve::Steps steps) { begin_incremental(steps, solve::LoadControl{}); }

    /// Starts the incremental path: p = 0, Δp = 1 / num_steps, and the control law installed.
    ///
    /// It sets the analysis up, sets u by start, resets the step counter, the easy-step streak,
    /// the report and the predictor history, and stores the law. It does not reset the model,
    /// its committed material state or the configuration, and it does not apply the law at
    /// p = 0. The reference load that the law scales is Model::loads(), also in a run that
    /// follows another one.
    ///
    /// With solve::Start::zero, the default, u = 0, so the first step of a run that follows
    /// another one starts its iterations from zero displacement over the committed material
    /// state of the run before. With solve::Start::converged, u takes the free degrees of
    /// freedom of Model::displacement(), the state of the last accepted step, so a run that
    /// follows a preload starts from the preloaded equilibrium:
    ///
    /// \code
    /// analysis.begin_incremental({.count = 4});  // the axial load, under load control
    /// // ... four calls of step()
    /// analysis.begin_incremental({.count = 96}, drift, solve::Start::converged);
    /// \endcode
    ///
    /// \tparam CS     control law modeling solve::Control<CS, ModelType> (checked)
    /// \param steps   requested steps of the run, count positive (not checked), and bisection
    ///                levels allowed per sub-increment
    /// \param scheme  control law, moved into the analysis
    /// \param start   displacement u at p = 0; solve::Start::zero by default
    template <typename CS>
    void begin_incremental(solve::Steps steps, CS scheme, solve::Start start = solve::Start::zero)
    {
        static_assert(solve::Control<CS, ModelType>,
                      "CS must satisfy solve::Control<CS, ModelType>");
        const int num_steps = steps.count;
        const int max_bisections = steps.max_bisections;

        setup();
        if (start == solve::Start::converged) {
            // The accepted unknowns of the problem: its free degrees of freedom only.
            std::as_const(*model_).unknowns(u_);
        } else {
            FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
        }

        dt_ = 1.0 / num_steps;
        dt0_ = dt_;
        max_bisections_ = max_bisections;
        time_ = 0.0;
        step_ = 0;
        easy_streak_ = 0;
        report_ = solve::StepReport{};
        reset_predictor();

        // Type-erase the scheme into a std::function
        apply_fn_ = [s = std::move(scheme)](double p, ModelType* m) mutable { s.apply(p, m); };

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
    bool step()
    {
        assert(active_ && "call begin_incremental() before step()");

        if (time_ >= 1.0 - 1.0e-14) {
            return false;
        }

        const double p_target = std::min(time_ + dt_, 1.0);

        trace(util::Level::info, "Step {}: p = {:.4f} → {:.4f}", step_ + 1, time_, p_target);

        report_ = solve::StepReport{
            .time_start = time_,
            .time_target = p_target,
        };

        return advance(p_target);
    }

    /// Advances in steps of Δp until p reaches p_target, under the persistent director.
    ///
    /// \return StepVerdict::proceed when p_target was reached; the verdict of the director
    ///         when it returned pause or stop after a step; StepVerdict::stop when a step
    ///         failed, which also happens once p = 1 when p_target is above 1, or when Δp ≤ 0
    solve::StepVerdict step_until(double p_target) { return step_until(p_target, director_); }

    /// Advances in requested steps of Δp until p reaches p_target, under the given director.
    ///
    /// After each accepted step the director, when not empty, receives a StepEvent (steps
    /// taken, p, u, no velocity) and the model; a verdict other than proceed ends the call.
    ///
    /// \param p_target  control parameter to reach [-]; the last step is shortened to it
    /// \param director  director evaluated after every step; empty for none
    /// \pre begin_incremental has run (checked by assert in debug builds only)
    /// \return as step_until(double)
    solve::StepVerdict step_until(double p_target, const solve::StepDirector<ModelType>& director)
    {
        assert(active_ && "call begin_incremental() before step_until()");

        while (time_ < p_target - 1e-14) {
            const double step_target = std::min(time_ + std::max(dt_, 0.0), p_target);

            report_ = solve::StepReport{
                .time_start = time_,
                .time_target = step_target,
            };

            if (!advance(step_target)) {
                return solve::StepVerdict::stop;
            }

            if (director) {
                solve::StepEvent ev{
                    static_cast<PetscInt>(step_), time_, u_, {} // no velocity in static analysis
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
    solve::StepVerdict step_n(int n) { return step_n(n, director_); }

    /// Advances n requested steps (step()) under the given director; empty for none.
    ///
    /// \pre begin_incremental has run (checked by assert in debug builds only)
    /// \return as step_n(int)
    solve::StepVerdict step_n(int n, const solve::StepDirector<ModelType>& director)
    {
        assert(active_ && "call begin_incremental() before step_n()");

        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }

            if (director) {
                solve::StepEvent ev{static_cast<PetscInt>(step_), time_, u_, {}};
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

    /// Sets the persistent director of step_until(double) and step_n(int); empty for none.
    void set_director(solve::StepDirector<ModelType> dir) { director_ = std::move(dir); }

    /// Increment Δp of the next requested step [-].
    double time_step() const { return dt_; }

    /// Sets the increment Δp of the next requested step [-].
    ///
    /// The value is not checked; with an adaptive increment it is clamped when used.
    void set_time_step(double dp) { dt_ = dp; }

    /// Sets the adaptive increment of the requested steps; std::nullopt switches it off.
    ///
    /// \param options  bounds, factors and thresholds of the increment, for example
    ///                 solve::StepSizing{}; empty for none, the default
    void set_step_sizing(std::optional<solve::StepSizing> options)
    {
        step_sizing_ = std::move(options);
    }

    /// Adaptive increment of the requested steps; empty when it is off.
    [[nodiscard]] const std::optional<solve::StepSizing>& step_sizing() const noexcept
    {
        return step_sizing_;
    }

    /// Switches the step trace of this analysis on or off.
    ///
    /// The trace goes through util::log under the source "NonlinearAnalysis", which also
    /// filters it by level: the progress of the steps, the cutbacks and the bisections are at
    /// info, the attempts of each solver profile at debug, and the runs that stop at warning.
    /// It affects only the messages of this analysis; observers and summaries keep their own
    /// control.
    void set_log(solve::Trace trace) noexcept { log_ = (trace == solve::Trace::on); }

    // =================================================================
    //  State transfer
    // =================================================================

    /// Borrowed state for the next engine: u, no velocity, p and the step count.
    ///
    /// The vector is not owned and stays valid while this analysis lives; its next step
    /// overwrites it.
    solve::Handoff handoff() const
    {
        return solve::Handoff{.displacement = u_,
                              .velocity = {},
                              .time = time_,
                              .step = static_cast<PetscInt>(step_)};
    }

    /// Creates the SNES on the communicator of the model, reads the options database and
    /// attaches the DM.
    ///
    /// \param model  model to solve; not owned, must outlive the analysis. setup() sets it up
    ///               (Model::setup) when its caller has not.
    explicit NonlinearAnalysis(ModelType& model) : NonlinearAnalysis(model, std::string_view{}) {}

    /// Creates the SNES on the communicator of the model with an options prefix, reads the
    /// options database and attaches the DM.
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
        FALL_N_PETSC_CHECK(SNESCreate(solve::detail::comm_of(std::as_const(model)), snes_.ptr()));
        if (!options_prefix.empty()) {
            FALL_N_PETSC_CHECK(
                SNESSetOptionsPrefix(snes_.get(), std::string{options_prefix}.c_str()));
        }
        FALL_N_PETSC_CHECK(SNESSetFromOptions(snes_.get()));
        if (const DM dm = solve::detail::dm_of(std::as_const(*model_)); dm != nullptr) {
            FALL_N_PETSC_CHECK(SNESSetDM(snes_.get(), dm));
        }
    }

    /// An analysis needs a model.
    NonlinearAnalysis() = delete;

    /// Releases the SNES, the predictor KSP, the vectors and the matrix.
    ~NonlinearAnalysis() = default;

    // Neither copyable nor movable.  setup() hands SNES the address of ctx_
    // as the context of FormResidual/FormJacobian.  A moved analysis would
    // leave SNES with the address of the source.  Build it in place from
    // the model.
    NonlinearAnalysis(const NonlinearAnalysis&) = delete;
    NonlinearAnalysis& operator=(const NonlinearAnalysis&) = delete;
    NonlinearAnalysis(NonlinearAnalysis&&) = delete;
    NonlinearAnalysis& operator=(NonlinearAnalysis&&) = delete;
};

} // namespace fall_n
