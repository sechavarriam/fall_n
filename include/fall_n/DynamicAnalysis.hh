// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::DynamicAnalysis, the implicit dynamic analysis on PETSc TS: it integrates
/// M ü + C u̇ + f_int(u) = f_ext(t) − Σ M ĝ_dir a_g(t) with the second-order TS interface, by
/// default with the generalized-α method of Chung and Hulbert (TSALPHA2), with the actions and
/// the viscous damping of the model (Rayleigh C = a₀ M + a₁ K_0), observers, step directors and
/// checkpoints [PETScUsersManual2026], [Hughes2000_FEMlinearStaticDynamic].

#include <cstddef>
#include <cstdio>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <vector>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <petscts.h>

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
#include <fall_n/solve/Damping.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/StepReport.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/TimeSpan.hh>
#include <fall_n/solve/detail/multigrid.hh>
#include <fall_n/solve/detail/record_attempt.hh>

namespace fall_n {

/// Implicit dynamic analysis of a Model on PETSc TS with the second-order interface.
///
/// It solves the semi-discrete equation of motion for the displacement u relative to the
/// moving base,
///
///     M ü + C u̇ + f_int(u) = f_ext(t) − Σ_dir M ĝ_dir a_g,dir(t),
///
/// through TSSetI2Function and TSSetI2Jacobian. The residual is
/// F(t, u, u̇, ü) = M ü + C u̇ + f_int(u) − f_ext(t) + Σ_dir a_g,dir(t) M ĝ_dir, and its
/// Jacobian is J = K_T(u) + v C + a M, with the shifts v = ∂u̇/∂u and a = ∂ü/∂u that the
/// integrator supplies [PETScUsersManual2026]. f_int and K_T come from the elements, so their
/// material and kinematic nonlinearity enter unchanged.
///
/// The actions are of the model. At every evaluation the analysis sets the time of the model
/// (Model::set_time) and takes its residual, f_int(u) − f_ext(t) + Σ_dir a_g,dir(t) M ĝ_dir
/// (Model::assemble_residual), to which it adds M ü and C u̇. f_ext(t) is the loads of the model
/// at the load factor that it holds, 0 for a model that no static analysis loaded, plus the
/// forces of its pattern (Model::set_pattern) or of its force function. Before a step is handed
/// to the model its time is set to the time of the step.
///
/// M is assembled once in setup(), and lent to the model for the influence vectors of its base
/// excitations (solve::prepare_excitation). When the model has a damping (Model::set_damping), C
/// is assembled once in setup() from M and the initial stiffness K_0, which the analysis lends
/// (solve::assemble_damping), and stays constant; Rayleigh damping gives
/// C = a₀ M + a₁ K_0. K_0 is the linear stiffness Σ K_e of the elements at u = 0 with the tangent
/// D₀ of the virgin material, so a gravity preload committed before setup() changes neither
/// K_0 nor C: the damping uses the stiffness of the structure before the preload, without the
/// geometric stiffness K_σ of the preload.
///
/// The TS type is TSALPHA2 by default, the generalized-α method of Chung and Hulbert (1993) for
/// second-order systems. With the spectral radius ρ∞ = 1, the PETSc default
/// (TSAlpha2SetRadius), α_m = α_f = γ = 1/2 and β = 1/4: the trapezoidal rule, or
/// average-acceleration Newmark method, second order and without numerical dissipation
/// [Hughes2000_FEMlinearStaticDynamic]; PETSc has no separate Newmark type. setup() reads the
/// PETSc options (-ts_type and others). Only second-order types work: the analysis registers
/// no right-hand side and no first-order IFunction, so explicit types such as euler or rk stop
/// with a PETSc error.
///
/// Solver profiles and PETSc options. One declared solve::Profile is active at a time
/// (select_profile) and is written into the SNES of the TS. The profile at index 0 is the
/// primary: after it is written, the PETSc options database is applied on top of it
/// (solve::detail::apply_user_options), so an option given on the command line, in
/// PETSC_OPTIONS or in a .petscrc file (-snes_type, -snes_rtol, -ksp_type, -pc_type, ...)
/// wins over it. The other profiles are fallbacks, written without the options on top; a
/// fallback resets what solve::Profile::write writes and leaves the rest as
/// the profile before left it, as NonlinearAnalysis describes.
///
/// A step that fails. The attempt of a step fails when the SNES of its stage does not converge or
/// a trial state leaves the domain of a material (DomainError). The analysis then follows the
/// protocol of NonlinearAnalysis: it tries the profiles after the active one in the order of the
/// list, over the same Δt, and when all fail it calls the failure callback with the failed
/// iterate as the trial displacement of the model, returns the model to the start of the step and
/// splits the step in two halves, each of them with every profile and with halves of its own, up
/// to set_max_bisections levels. The material commits at the end of each half and the observers
/// hear of the requested instants alone. A step that still fails is undone as a whole: u, u̇, ü,
/// the model, the time, the step number and Δt are those of its start, and the call returns
/// false. Δt keeps its value after a step that was split.
///
/// A SNES that stops by the size of its step has not converged, unless the
/// solve::ResidualAcceptance rule of the profile admits that reason and the residual is within
/// its limit. The other reasons of the rule are for NonlinearAnalysis alone. setup() puts this
/// test in the TSAdapt of the TS (TSAdaptSetCheckStage), in place of one that the program had put
/// there.
///
/// The integrator keeps no state between two steps but u, u̇ and ü. The analysis holds ü too and
/// hands it to TSALPHA2 through its predictor (TSAlpha2SetPredictor), whose own copy is the one of
/// the last iterate after a failed attempt. A step tried again therefore starts from the state of
/// the first attempt, bit by bit, and so does the first step after restore().
///
/// Two ways to run. The batch solve() calls TSSolve, and the TS monitor runs the post-step
/// pipeline after each step. The single-step API (step, step_until, step_n) calls TSStep and runs
/// the pipeline itself. The pipeline sets the time of the model to the time of the step, hands u
/// to it, committed when the commit rule is on and as its trial state otherwise, and notifies
/// the observer and the monitor callback.
///
/// Every member that calls PETSc throws petsc::Error when a call fails, and raises again an
/// exception thrown inside a TS callback (FALL_N_PETSC_CHECK).
///
/// The analysis is built in place from a reference to the model, keeps its address, and is
/// neither default-constructible, copyable nor movable. The model must outlive it (not
/// checked). The template argument deduces from the model:
///
/// \code
/// DynamicAnalysis dyn{model};  // DynamicAnalysis<decltype(model)>
/// \endcode
///
/// \tparam ModelType  problem that the analysis integrates: a Model, a solve::Problem, or any
///                    type with the capabilities of the requires clause
template <typename ModelType>
    requires solve::ResidualAssembling<ModelType> && solve::TangentAssembling<ModelType> &&
             solve::MassAssembling<ModelType> && solve::HistoryCommitting<ModelType> &&
             solve::StateCheckpointing<ModelType> && solve::TimeDependent<ModelType>
class DynamicAnalysis {
public:
    using model_type = ModelType; ///< problem type, ModelType

private:
    ModelType* model_;    ///< the model; not owned, never null, it must outlive the analysis
    petsc::OwnedTS ts_{}; ///< the TS on the DM of the model, made by the constructor; owned

    petsc::OwnedMat M_{}; ///< mass matrix M, assembled once in setup(); owned
    /// Damping matrix C, assembled in setup() when a damping is set, null otherwise; owned.
    petsc::OwnedMat C_{};
    /// Jacobian J = K_T(u) + v C + a M, refilled by every I2Jacobian call; owned.
    petsc::OwnedMat K_eff_{};
    /// Initial stiffness K_0 at u = 0 with the virgin tangent D₀, input of the damping; owned.
    petsc::OwnedMat K0_{};

    petsc::OwnedUnknowns u_{}; ///< global displacement u, the TS solution vector [L], [rad]
    petsc::OwnedUnknowns v_{}; ///< global velocity u̇, the TS time-derivative vector [L/T], [rad/T]
    petsc::OwnedUnknowns r_{}; ///< residual vector registered with TSSetI2Function

    petsc::OwnedUnknowns a_{};       ///< acceleration ü of the state u, u̇ [L/T²], see has_a_
    petsc::OwnedUnknowns u_start_{}; ///< u at the start of the attempt in course [L]
    petsc::OwnedUnknowns v_start_{}; ///< u̇ at the start of the attempt in course [L/T]
    double attempt_dt_{0.0};         ///< Δt of the attempt in course [T]
    /// True when a_ is the acceleration of u and u̇. It is false before the first step and after a
    /// restart, where TSALPHA2 estimates it.
    bool has_a_{false};
    /// True from restore() to the next accepted attempt: a_ then wins over the estimate of a TS
    /// that restarts.
    bool holds_a_{false};
    bool primed_{false};    ///< true when the predictor ran in the attempt in course
    bool estimated_{false}; ///< true when a_ is the estimate of the attempt in course

    /// Start of a requested step.
    struct StepStart {
        double time{0.0};      ///< time [T]
        PetscInt step{0};      ///< step number [-]
        double time_step{0.0}; ///< Δt that the step was asked with [T]
    };
    StepStart start_{};             ///< start of the requested step in course
    solve::StepReport report_{};    ///< report of the last requested step
    int max_bisections_{4};         ///< levels of halves of a step that fails
    std::size_t written_profile_{}; ///< index of the profile that the SNES holds

    /// Failure callback, run when every profile failed on an interval.
    using FailureCallback = std::function<void(const ModelType&, const solve::StepReport&)>;
    FailureCallback failure_callback_{}; ///< failure callback; empty for none

    bool is_setup_{false}; ///< true after setup(); setup() then returns at once

    util::Timer timer_; ///< wall-clock timers of the sections setup, solve and post

    /// Callback after each converged step: callback(step, t, u, u̇) with borrowed global vectors.
    using MonitorCallback =
        std::function<void(PetscInt step, double t, petsc::Unknowns u, petsc::Unknowns v)>;
    MonitorCallback monitor_callback_; ///< monitor callback; empty means none

    solve::detail::Callbacks<ModelType> observer_; ///< observer; empty members are skipped

    solve::StepDirector<ModelType>
        director_; ///< director of step_until and step_n; empty means none

    /// Step and time of the last run of the post-step pipeline. A second report of the same
    /// converged step (by the TS monitor and the single-step API) is skipped.
    PetscInt last_post_step_{-1};
    double last_post_time_{-std::numeric_limits<double>::infinity()}; ///< see last_post_step_
    bool commit_rule_{true}; ///< true: the post-step pipeline commits the material state
    bool notify_{true};      ///< true: the post-step pipeline notifies observer and monitor
    /// Declared nonlinear solve profiles of the SNES inside TS; empty means the defaults.
    std::vector<solve::Profile> profiles_{};
    std::size_t profile_index_{0}; ///< requested index of the active profile, clamped when read

public:
    /// Copy of the state of the analysis, made by checkpoint() and put back by restore().
    struct Checkpoint {
        typename ModelType::checkpoint_type model; ///< copy of the model and its material state
        petsc::OwnedUnknowns displacement{};       ///< copy of u; empty when u did not exist
        petsc::OwnedUnknowns velocity{};           ///< copy of u̇; empty when u̇ did not exist
        petsc::OwnedUnknowns acceleration{};       ///< copy of ü; empty before the first step
        double time{0.0};                          ///< TS time [T]
        PetscInt step{0};                          ///< TS step number [-]
        double time_step{0.0};                     ///< TS time step Δt [T]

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
            petsc::detail::write_vec(out, velocity);
            petsc::detail::write_vec(out, acceleration);
            out.write(time);
            out.write(step);
            out.write(time_step);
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
            petsc::detail::read_vec(in, velocity);
            petsc::detail::read_vec(in, acceleration, displacement);
            in.read(time);
            in.read(step);
            in.read(time_step);
        }
    };

    using checkpoint_type = Checkpoint; ///< checkpoint type of the Checkpointable concept

private:
    /// Context of the TS callbacks, registered with the address of ctx_.
    struct Context {
        DynamicAnalysis* self; ///< the analysis
        ModelType* model;      ///< its model
    };
    Context ctx_{}; ///< context of the TS callbacks; filled by setup()

    solve::detail::RestartWriter restart_{}; ///< restart file; none by default

    /// Name of the analysis in a restart file.
    static constexpr std::string_view restart_kind = "DynamicAnalysis";

    /// Declared profiles, or the default list (Newton with backtracking) when none is declared.
    [[nodiscard]] const std::vector<solve::Profile>& active_profiles() const noexcept
    {
        return solve::detail::active_profiles(profiles_);
    }

    /// Profile at profile_index_, clamped to the last one.
    [[nodiscard]] const solve::Profile& active_profile() const noexcept
    {
        return solve::detail::select_profile(profiles_, profile_index_);
    }

    /// Applies the active profile to the SNES of the TS and, when it is the primary (index
    /// 0), the PETSc options on top of it (solve::detail::apply_user_options).
    ///
    /// The options reach the SNES, its KSP, PC and line search; the TS settings that
    /// TSSetFromOptions already read are not read again.
    void apply_profile() { apply_profile(profile_index()); }

    /// Applies the profile at index in the same way, for an attempt with a fallback.
    /// \pre index is below the number of profiles
    void apply_profile(std::size_t index)
    {
        SNES snes{nullptr};
        FALL_N_PETSC_CHECK(TSGetSNES(ts_, &snes));
        if (snes != nullptr) {
            active_profiles()[index].write(snes);
            if (index == 0) {
                solve::detail::apply_user_options(snes);
            }
            KSP ksp{nullptr};
            FALL_N_PETSC_CHECK(SNESGetKSP(snes, &ksp));
            solve::detail::prepare_multigrid(std::as_const(*model_), ksp, K_eff_.get());
        }
        written_profile_ = index;
    }

    /// Makes the TS fail when the SNES of a stage stopped by the size of its step and the profile in
    /// force does not accept its residual (solve::Profile::assess). PETSc takes that stop as
    /// converged.
    void install_stage_check()
    {
        const auto check = [](TSAdapt, TS ts, PetscReal, Vec, PetscBool* accept) -> PetscErrorCode {
            PetscFunctionBeginUser;
            const PetscErrorCode status = petsc::guard([&] {
                SNES snes{nullptr};
                FALL_N_PETSC_CHECK(TSGetSNES(ts, &snes));
                SNESConvergedReason reason{SNES_CONVERGED_ITERATING};
                FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes, &reason));
                if (reason != SNES_CONVERGED_SNORM_RELATIVE) {
                    return;
                }
                PetscReal norm{0.0};
                FALL_N_PETSC_CHECK(SNESGetFunctionNorm(snes, &norm));
                void* ctx_ptr{nullptr};
                FALL_N_PETSC_CHECK(TSGetI2Function(ts, nullptr, nullptr, &ctx_ptr));
                const DynamicAnalysis& self = *static_cast<Context*>(ctx_ptr)->self;
                const solve::Profile& profile = self.active_profiles()[self.written_profile_];
                if (!profile.assess(reason, static_cast<double>(norm)).accepted) {
                    *accept = PETSC_FALSE;
                    FALL_N_PETSC_CHECK(TSSetConvergedReason(ts, TS_DIVERGED_NONLINEAR_SOLVE));
                }
            });
            PetscFunctionReturn(status);
        };
        TSAdapt adapt{nullptr};
        FALL_N_PETSC_CHECK(TSGetAdapt(ts_, &adapt));
        FALL_N_PETSC_CHECK(TSAdaptSetCheckStage(adapt, check));
    }

    /// Hands the acceleration of the state to TSALPHA2 through its predictor, when the TS has that
    /// type; TSSetType drops it.
    void install_predictor()
    {
        PetscBool alpha = PETSC_FALSE;
        FALL_N_PETSC_CHECK(
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(ts_.get()), TSALPHA2, &alpha));
        if (alpha == PETSC_TRUE) {
            const auto predictor = [](TS ts, Vec u_start, Vec v_start, Vec a_start, Vec guess,
                                      void* ctx_ptr) -> PetscErrorCode {
                PetscFunctionBeginUser;
                const PetscErrorCode status = petsc::guard([&] {
                    static_cast<Context*>(ctx_ptr)->self->prime(ts, u_start, v_start, a_start,
                                                                guess);
                });
                PetscFunctionReturn(status);
            };
            FALL_N_PETSC_CHECK(TSAlpha2SetPredictor(ts_, predictor, &ctx_));
        }
    }

    /// Makes the vector of the acceleration and those of the start of an attempt, once.
    void make_acceleration()
    {
        if (!a_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_, a_.ptr()));
            FALL_N_PETSC_CHECK(VecDuplicate(u_, u_start_.ptr()));
            FALL_N_PETSC_CHECK(VecDuplicate(u_, v_start_.ptr()));
        }
    }

    /// Gives the first iterate of an attempt, u at its start, which is the guess that PETSc takes
    /// without a predictor, and settles the acceleration at its start.
    ///
    /// The acceleration of the analysis goes into the one of the integrator when the analysis has
    /// it, and the other way when the integrator has just estimated it. The two half steps with
    /// which a TS that restarts makes its estimate (backward Euler, α_m = α_f = γ = 1 and
    /// β = 1/2) use no acceleration and pass by.
    void prime(TS ts, Vec u_start, Vec v_start, Vec a_start, Vec guess)
    {
        FALL_N_PETSC_CHECK(VecCopy(u_start, guess));
        PetscReal alpha_m{0.0};
        PetscReal alpha_f{0.0};
        PetscReal gamma{0.0};
        PetscReal beta{0.0};
        FALL_N_PETSC_CHECK(TSAlpha2GetParams(ts, &alpha_m, &alpha_f, &gamma, &beta));
        if (alpha_m == 1.0 && alpha_f == 1.0 && gamma == 1.0 && beta == 0.5) {
            has_a_ = has_a_ && holds_a_;
            return;
        }
        make_acceleration();
        if (has_a_) {
            FALL_N_PETSC_CHECK(VecCopy(a_, a_start));
        } else {
            FALL_N_PETSC_CHECK(VecCopy(a_start, a_));
            has_a_ = true;
            estimated_ = true;
        }
        FALL_N_PETSC_CHECK(VecCopy(u_start, u_start_));
        FALL_N_PETSC_CHECK(VecCopy(v_start, v_start_));
        attempt_dt_ = time_step();
        primed_ = true;
    }

    /// Takes a_ from the start to the end of an attempt that converged, with the update of the
    /// generalized-α method in the operations and the order of TSALPHA2:
    /// ü₁ = (u₁ − u₀ − Δt u̇₀) / (β Δt²) − (1 − 2β)/(2β) ü₀.
    void advance_acceleration()
    {
        if (!primed_) {
            has_a_ = false; // an integrator that calls no predictor
            return;
        }
        PetscReal beta{0.0};
        FALL_N_PETSC_CHECK(TSAlpha2GetParams(ts_, nullptr, nullptr, nullptr, &beta));
        const double dt = attempt_dt_;
        FALL_N_PETSC_CHECK(VecAYPX(u_start_, -1.0, u_));
        FALL_N_PETSC_CHECK(VecAXPY(u_start_, -dt, v_start_));
        FALL_N_PETSC_CHECK(
            VecAXPBY(u_start_, -(1 - 2 * beta) / (2 * beta), 1 / (dt * dt * beta), a_));
        std::swap(a_, u_start_);
    }

    /// Takes note of the start of a requested step, the state that the TS holds, and opens its
    /// report.
    void open_step()
    {
        start_ = {.time = time(), .step = num_steps(), .time_step = time_step()};
        report_ = solve::StepReport{
            .time_start = start_.time,
            .time_target = start_.time + start_.time_step,
        };
        report_.last.p_start = report_.time_start;
        report_.last.p_target = report_.time_target;
        primed_ = false;
        estimated_ = false;
    }

    /// Reason of the TS after an attempt; a negative one is a failure.
    [[nodiscard]] TSConvergedReason ts_reason() const
    {
        TSConvergedReason reason{TS_CONVERGED_ITERATING};
        FALL_N_PETSC_CHECK(TSGetConvergedReason(ts_, &reason));
        return reason;
    }

    /// Records in the report the attempt that has just run with the profile that the SNES holds.
    /// \return the iterations of its SNES
    int record_attempt(bool accepted)
    {
        SNES snes{nullptr};
        FALL_N_PETSC_CHECK(TSGetSNES(ts_, &snes));
        SNESConvergedReason reason{SNES_CONVERGED_ITERATING};
        PetscInt its{0};
        PetscReal norm{0.0};
        FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes, &reason));
        FALL_N_PETSC_CHECK(SNESGetIterationNumber(snes, &its));
        FALL_N_PETSC_CHECK(SNESGetFunctionNorm(snes, &norm));
        const solve::Profile& profile = active_profiles()[written_profile_];
        const auto residual = static_cast<double>(norm);
        solve::Acceptance verdict{};
        if (accepted) {
            verdict = profile.assess(reason, residual);
            verdict.accepted = true;
        }
        solve::detail::record_attempt(snes, report_, profile, reason, residual, verdict);
        return static_cast<int>(its);
    }

    /// Closes an attempt that converged: its report and the acceleration at its end.
    void accept_attempt()
    {
        report_.num_iter += record_attempt(true);
        report_.num_substeps += 1;
        report_.converged = true;
        advance_acceleration();
        holds_a_ = false;
        primed_ = false;
        estimated_ = false;
    }

    /// Closes an attempt that failed: its report, the trial state of the model, and the estimate
    /// of the acceleration, which the next attempt makes with its own profile and Δt.
    void reject_attempt()
    {
        record_attempt(false);
        has_a_ = has_a_ && !estimated_;
        primed_ = false;
        estimated_ = false;
        model_->revert();
    }

    /// Runs TSStep over [t, t + dt] from the state that the TS holds.
    /// \return true when it converged
    bool attempt(double t, double dt)
    {
        FALL_N_PETSC_CHECK(TSSetTime(ts_, t));
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt));
        FALL_N_PETSC_CHECK(TSSetConvergedReason(ts_, TS_CONVERGED_ITERATING));
        report_.last.p_start = t;
        report_.last.p_target = t + dt;
        FALL_N_PETSC_CHECK(TSStep(ts_));
        return ts_reason() >= 0;
    }

    /// Closes an interval on which every profile failed: shows the failed iterate to the failure
    /// callback, as the trial displacement of the model at the end t + dt of the interval, and
    /// returns the model to its start t. The TS leaves u and u̇ as they were.
    void roll_back(double t, double dt)
    {
        report_.num_failures += 1;
        report_.converged = false;
        if (failure_callback_) {
            SNES snes{nullptr};
            FALL_N_PETSC_CHECK(TSGetSNES(ts_, &snes));
            Vec iterate{nullptr};
            FALL_N_PETSC_CHECK(SNESGetSolution(snes, &iterate));
            if (iterate != nullptr) {
                model_->set_time(t + dt);
                model_->set_trial(petsc::Unknowns{iterate});
            }
            failure_callback_(*model_, report_);
        }
        model_->revert();
        if (!commit_rule_) {
            model_->set_time(t);
            model_->set_trial(u_);
        }
    }

    /// Integrates [t, t + dt] with the profiles in their order, from the active one on, and by
    /// halves when all of them fail.
    ///
    /// The first half is handed to the model at its end. The caller hands over the whole interval.
    ///
    /// \param t      start of the interval, the time of the state that the TS holds [T]
    /// \param dt     length of the interval [T]
    /// \param level  depth of this call; 0 for the requested step, whose attempt with the active
    ///               profile has run and failed
    /// \param kept   state at the start of the requested step, made before its first half
    /// \return true when the whole interval converged
    bool advance(double t, double dt, int level, std::optional<Checkpoint>& kept)
    {
        report_.bisection_depth = std::max(report_.bisection_depth, level);
        for (std::size_t k = profile_index(); k < active_profiles().size(); ++k) {
            if (level > 0 || k > profile_index()) {
                if (written_profile_ != k) {
                    apply_profile(k);
                }
                if (attempt(t, dt)) {
                    accept_attempt();
                    return true;
                }
            }
            reject_attempt();
        }
        roll_back(t, dt);
        if (level >= max_bisections_) {
            util::info("DynamicAnalysis", "the step at t={:.6e} did not converge with dt={:.3e}", t,
                       dt);
            return false;
        }
        const double half = 0.5 * dt;
        util::info("DynamicAnalysis",
                   "the step at t={:.6e} did not converge with dt={:.3e}: two steps of {:.3e}", t,
                   dt, half);
        if (!kept) {
            kept = checkpoint();
        }
        if (!advance(t, half, level + 1, kept)) {
            return false;
        }
        model_->set_time(t + half);
        hand_over(u_);
        return advance(t + half, half, level + 1, kept);
    }

    /// Completes the requested step of start_ after its attempt with the active profile failed.
    ///
    /// \return true when the step reached its end, which the caller hands to the model; false when
    ///         it was undone, with the analysis and the model at its start
    bool rescue()
    {
        const StepStart start = start_;
        std::optional<Checkpoint> kept{};
        const bool done = advance(start.time, start.time_step, 0, kept);
        if (!done && kept) {
            put_back(*kept);
        }
        if (!done && !commit_rule_) {
            model_->set_time(start.time);
            model_->set_trial(u_);
        }
        FALL_N_PETSC_CHECK(TSSetTime(ts_, done ? start.time + start.time_step : start.time));
        FALL_N_PETSC_CHECK(TSSetStepNumber(ts_, done ? start.step + 1 : start.step));
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, start.time_step));
        if (written_profile_ != profile_index()) {
            apply_profile();
        }
        report_.converged = done;
        return done;
    }

    /// Puts back the model, u, u̇ and ü of a checkpoint. The integrator restarts when the
    /// checkpoint has no acceleration.
    void put_back(const Checkpoint& checkpoint)
    {
        model_->revert();
        model_->restore(checkpoint.model);
        if (checkpoint.displacement && u_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.displacement, u_));
        }
        if (checkpoint.velocity && v_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.velocity, v_));
        }
        has_a_ = static_cast<bool>(checkpoint.acceleration);
        holds_a_ = has_a_;
        if (has_a_) {
            make_acceleration(); // an analysis that resumes has taken no step
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.acceleration, a_));
        } else {
            FALL_N_PETSC_CHECK(TSRestartStep(ts_));
        }
    }

    /// Time step after a step that ended at a distance left from the final time, by the rule of
    /// TS_EXACTFINALTIME_MATCHSTEP: dt, or what is left when dt reaches it or falls short of it by
    /// 1 %, or half of what is left when two steps cover it.
    [[nodiscard]] static double match_end(double dt, double left)
    {
        if (1.01 * dt >= left) {
            return left;
        }
        return 2.0 * dt > left ? 0.5 * left : dt;
    }

    /// SNES of the implicit stage of ts, or nullptr when ts is null or has none.
    [[nodiscard]] static SNES stage_solver_(TS ts) noexcept
    {
        SNES snes = nullptr;
        if (ts == nullptr || TSGetSNES(ts, &snes) != PETSC_SUCCESS) {
            return nullptr;
        }
        return snes;
    }

    /// TS residual callback: F(t, u, u̇, ü), see assemble_residual_.
    ///
    /// A trial state outside a material's domain (DomainError) is reported to the SNES of
    /// the stage as a function domain error; any other exception is kept and raised again by
    /// the FALL_N_PETSC_CHECK around the TS call (petsc::guard).
    static PetscErrorCode
    I2Function(TS ts, PetscReal t, Vec U, Vec Udot, Vec Uddot, Vec F, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(stage_solver_(ts), [&] {
            assemble_residual_(static_cast<Context*>(ctx_ptr), t, petsc::Unknowns{U},
                               petsc::Unknowns{Udot}, petsc::Unknowns{Uddot}, petsc::Unknowns{F});
        });
        PetscFunctionReturn(status);
    }

    /// Assembles F = f_int(u) − f_ext(t) + Σ a_g(t) M ĝ_dir + M ü + C u̇ into F.
    ///
    /// M ü and C u̇ are those of the unknowns. The inertia and the damping of the prescribed
    /// values that move, M_fc ü_D + C_fc u̇_D, are in the residual of the model.
    ///
    /// The model writes its residual at the time t of the evaluation (Model::set_time, then
    /// Model::assemble_residual): its prescribed values u_D(t), its internal force at u + u_D(t)
    /// and its actions, the external force and the base excitations. The inertia and the
    /// damping are added to it.
    static void assemble_residual_(Context* ctx,
                                   PetscReal t,
                                   petsc::Unknowns U,
                                   petsc::Unknowns Udot,
                                   petsc::Unknowns Uddot,
                                   petsc::Unknowns F)
    {
        auto* self = ctx->self;
        auto* model = ctx->model;

        // 1. The residual of the model at the time of the evaluation: its prescribed values
        //    u_D(t), its internal force at the unknowns and its actions,
        //    F = f_int(u) − f_ext(t) + Σ a_g(t) M ĝ (Model::set_time, Model::assemble_residual).
        solve::detail::set_time(*model, t, self->time_step());
        model->assemble_residual(U, F);

        // 2. F += M ü
        FALL_N_PETSC_CHECK(MatMultAdd(self->M_, Uddot, F, F));

        // 3. F += C u̇, when there is damping
        if (self->C_) {
            FALL_N_PETSC_CHECK(MatMultAdd(self->C_, Udot, F, F));
        }
    }

    /// TS Jacobian callback: J = K_T(u) + v C + a M, see assemble_jacobian_.
    ///
    /// A DomainError is reported to the SNES of the stage as a Jacobian domain error,
    /// after J and P are assembled; any other exception is kept and raised again (petsc::guard).
    static PetscErrorCode I2Jacobian(TS ts,
                                     PetscReal t,
                                     Vec U,
                                     Vec /*Udot*/,
                                     Vec /*Uddot*/,
                                     PetscReal v,
                                     PetscReal a,
                                     Mat J_mat,
                                     Mat P_mat,
                                     void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(stage_solver_(ts), J_mat, P_mat, [&] {
            assemble_jacobian_(static_cast<Context*>(ctx_ptr), t, petsc::Unknowns{U}, v, a, J_mat);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles J = K_T(u) + a M + v C into J_mat.
    ///
    /// K_T is the tangent stiffness of the model (Model::assemble_K_T) at the local displacement
    /// u + u_D(t). J_mat is also
    /// the preconditioner matrix: setup() registers K_eff_ for both.
    ///
    /// \param v  shift ∂u̇/∂u of the integrator [1/T]
    /// \param a  shift ∂ü/∂u of the integrator [1/T²]
    static void assemble_jacobian_(
        Context* ctx, PetscReal t, petsc::Unknowns U, PetscReal v, PetscReal a, Mat J_mat)
    {
        auto* self = ctx->self;
        auto* model = ctx->model;

        // ── 1. Tangent stiffness K_T(u) ─────────────────────────────

        model->set_time(t);
        model->assemble_K_T(U, J_mat);

        // ── 2. J += a M and J += v C ──
        //  SUBSET_NONZERO_PATTERN: J holds the nonzeros of the terms of the model, such as
        //  the bar-to-host entries of a tie, of which the patterns of M and C are a subset;
        //  SAME_NONZERO_PATTERN would fail.
        FALL_N_PETSC_CHECK(MatAXPY(J_mat, a, self->M_, SUBSET_NONZERO_PATTERN));
        if (self->C_) {
            FALL_N_PETSC_CHECK(MatAXPY(J_mat, v, self->C_, SUBSET_NONZERO_PATTERN));
        }
    }

    /// TS monitor callback, which TSSolve calls before each step and after the last one: it closes
    /// the step that has just converged, runs post_step with u and u̇ of the TS (TS2GetSolution) and
    /// opens the next step.
    static PetscErrorCode Monitor(TS ts, PetscInt step, PetscReal t, Vec U, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard([&] {
            auto* self = static_cast<Context*>(ctx_ptr)->self;
            Vec V;
            FALL_N_PETSC_CHECK(TS2GetSolution(ts, &U, &V));
            const bool advanced = step > self->start_.step;
            if (advanced) {
                self->accept_attempt();
            }
            self->post_step(step, t, petsc::Unknowns{U}, petsc::Unknowns{V});
            if (advanced && self->ts_reason() == TS_CONVERGED_ITERATING) {
                self->open_step();
            }
        });
        PetscFunctionReturn(status);
    }

    /// Hands the solution U of a converged step to the model: committed when the commit rule
    /// is automatic (Model::commit), and left as its trial displacement when the rule is manual
    /// (Model::set_trial). The field is U plus the prescribed values that the model holds.
    void hand_over(petsc::Unknowns U)
    {
        if (commit_rule_) {
            model_->commit(U);
        } else {
            model_->set_trial(U);
        }
    }

    /// Post-step pipeline, run after every converged step by Monitor and by step().
    ///
    /// It returns at once when step equals the last processed step and t is within 10⁻¹⁴ of its
    /// time, so a step reported twice is processed once. Otherwise it evaluates the prescribed
    /// values at t, the time of the step, and hands U to the model,
    /// committed when the commit rule is on and as its trial displacement otherwise, and, when
    /// notifications are on, calls the on_step of the observer and then the monitor callback. The
    /// restart file is written last, when the step is one of those to write.
    ///
    /// \param step  TS step number [-]
    /// \param t     TS time [T]
    /// \param U     global displacement of the TS; borrowed
    /// \param V     global velocity of the TS; borrowed
    void post_step(PetscInt step, double t, petsc::Unknowns U, petsc::Unknowns V)
    {

        if (step == last_post_step_ && std::abs(t - last_post_time_) < 1e-14) {
            return;
        }

        last_post_step_ = step;
        last_post_time_ = t;

        // The actions of the model at the time of the step. The last residual of the
        // integrator left those of its stage time, t_n + alpha_f dt, which is not the end
        // of the step for every integrator.
        model_->set_time(t);
        hand_over(U);

        if (notify_ && observer_.on_step) {
            solve::StepEvent ev{step, t, U, V};
            observer_.on_step(ev, *model_);
        }

        if (notify_ && monitor_callback_) {
            monitor_callback_(step, t, U, V);
        }

        if constexpr (solve::StateArchiving<DynamicAnalysis>) {
            if (commit_rule_ && step > 0) {
                restart_.write(*this, solve::detail::comm_of(std::as_const(*model_)), restart_kind,
                               step);
            }
        }
    }

    /// Assembles C, with the initial stiffness K_0 that it takes, when the problem has a damping
    /// set. A problem that assembles no damping, or that has none set, leaves C empty.
    void assemble_damping()
    {
        if constexpr (solve::detail::Damped<ModelType>) {
            if (solve::detail::damped(std::as_const(*model_))) {
                if (!K0_) {
                    assemble_K_0();
                }
                if (!C_) {
                    C_ = model_->make_matrix();
                }
                solve::assemble_damping(*model_, M_, K0_, C_);
            }
        }
    }

    /// Assembles the initial stiffness K_0 into a matrix of the model (Model::make_matrix).
    ///
    /// Model::assemble_K sums the linear stiffness K_e of every element, built at u = 0 with the
    /// tangent D₀ of the virgin material and no history. K_0 is therefore the stiffness of the
    /// structure before any preload, also when a gravity preload was committed before setup(),
    /// and it holds no geometric stiffness K_σ.
    void assemble_K_0()
    {
        static_assert(solve::StiffnessAssembling<ModelType>,
                      "the damping of DynamicAnalysis takes the initial stiffness K_0: the "
                      "problem must model solve::StiffnessAssembling");
        K0_ = model_->make_matrix();

        // The elements assemble the stiffness of the virgin material at u = 0,
        // so a preload committed before setup() does not change K₀.
        model_->assemble_K(K0_);
    }

public:
    /// The model that the analysis integrates.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// The model that the analysis integrates, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// The PETSc TS, owned by the analysis, for settings this class does not expose
    /// (TSAlpha2SetRadius, ...).
    ///
    /// The analysis uses the predictor of TSALPHA2 (TSAlpha2SetPredictor) to keep the acceleration
    /// of the state, and setup() sets two switches, on which the PETSc options win. It turns
    /// TSSetErrorIfStepFails off, so that a step that fails comes back to the analysis; with it on,
    /// TSStep throws petsc::Error at the first failed attempt. And without an adaptive scheme it
    /// sets TSSetMaxStepRejections to zero: PETSc otherwise answers a DomainError by itself with a
    /// quarter of Δt, which it then keeps for the rest of the run.
    TS ts() const { return ts_; }

    /// Sets how many times a step that fails with every profile is split in halves.
    ///
    /// It holds for step(), step_until(), step_n() and solve(). With n levels the smallest step is
    /// Δt / 2ⁿ; with 0 a step that fails returns false at once.
    ///
    /// \param levels  levels of halves, 4 by default
    /// \throws fall_n::Error of kind usage when levels is negative
    void set_max_bisections(int levels)
    {
        if (levels < 0) {
            throw Error{ErrorKind::usage,
                        "fall_n::DynamicAnalysis::set_max_bisections: a negative number of levels"};
        }
        max_bisections_ = levels;
    }

    /// Levels of halves of a step that fails.
    [[nodiscard]] int max_bisections() const noexcept { return max_bisections_; }

    /// Sets the failure callback; an empty function removes it.
    ///
    /// It runs when every profile failed on an interval, the requested step or one of its halves,
    /// before the model returns to the start of the interval. The model shows the failed iterate
    /// in trial_displacement(), at the end of the interval, and the report has the attempts so
    /// far.
    void set_failure_callback(FailureCallback cb) { failure_callback_ = std::move(cb); }

    /// Report of the last requested step: its interval in time, its attempts, its halves and
    /// whether it converged.
    [[nodiscard]] const solve::StepReport& report() const noexcept { return report_; }

    /// Declares the nonlinear solve profiles of the SNES inside TS.
    ///
    /// One declared profile is active at a time (select_profile); the representation is the
    /// one NonlinearAnalysis uses. After setup() the active profile is applied at once, with
    /// the PETSc options on top when it is the primary (index 0).
    ///
    /// \param profiles  the profiles; an empty list restores the defaults
    void set_profiles(std::vector<solve::Profile> profiles)
    {
        profiles_ = std::move(profiles);
        if (is_setup_) {
            apply_profile();
        }
    }

    /// Declared profiles, or the default list when none is declared.
    [[nodiscard]] const std::vector<solve::Profile>& profiles() const noexcept
    {
        return active_profiles();
    }

    /// Makes the profile at index active; after setup() it is applied at once, with the PETSc
    /// options on top when it is the primary (profile_index() 0). An index past the end
    /// selects the last profile.
    void select_profile(std::size_t index)
    {
        profile_index_ = index;
        if (is_setup_) {
            apply_profile();
        }
    }

    /// Index of the active profile, the requested index clamped to the list.
    [[nodiscard]] std::size_t profile_index() const noexcept
    {
        const auto& profiles = active_profiles();
        return std::min(profile_index_, profiles.empty() ? std::size_t{0} : profiles.size() - 1);
    }

    /// The active profile.
    [[nodiscard]] const solve::Profile& profile() const noexcept { return active_profile(); }

    /// Rebuilds C and the influence vectors M ĝ_dir after the caller has edited M after setup().
    ///
    /// When the model has a damping it lends the current M and K_0 to the model, which writes C
    /// (solve::assemble_damping); C is created if needed and K_0 is assembled only if it does not
    /// exist yet. It then lends M for the influence vectors of the base excitations
    /// (solve::prepare_excitation). It does not reassemble M: an edit of M goes through
    /// mass_matrix().
    ///
    /// \throws fall_n::Error of kind usage when called before setup()
    void refresh_mass_terms()
    {
        if (!is_setup_) {
            throw Error{ErrorKind::usage,
                        "fall_n::DynamicAnalysis::refresh_mass_terms: requires setup()."};
        }
        assemble_damping();
        solve::prepare_excitation(*model_, M_);
    }

    /// Sets a callback called after each converged step with (step, t, u, u̇).
    ///
    /// It runs after the observer, also when an observer is set, and only while notifications
    /// are on.
    void set_monitor(MonitorCallback mc) { monitor_callback_ = std::move(mc); }

    /// Sets the observer from its three callbacks.
    ///
    /// on_step runs after every converged step, in step(), step_until(), step_n() and solve().
    /// on_start and on_end run only in solve().
    void set_observer(solve::detail::Callbacks<ModelType> obs) { observer_ = std::move(obs); }

    /// Sets as observer any object with on_start, on_step and on_end, such as an Observers
    /// composite or an ObserverList (solve::detail::make_callbacks).
    ///
    /// \pre obs outlives the analysis or the next set_observer (not checked)
    template <typename Obs>
    void set_observer(Obs& obs)
    {
        observer_ = solve::detail::make_callbacks<ModelType>(obs);
    }

    /// Prepares the analysis; the stepping and solve members call it, and later calls return
    /// at once.
    ///
    /// It sets the problem up when it has a setup (Model::setup, which does nothing when it has
    /// run), gives u and u̇ the initial state of the problem (solve::StateInitializing, the
    /// initial conditions of the pattern of a model) unless set_initial_* made them, or zero
    /// for a problem without one, assembles M (Model::assemble_M), assembles
    /// K_0 and C when the model has a damping, lends M to the model for the influence vectors of
    /// its base excitations,
    /// creates J, registers the TS callbacks with the context ctx_, hands u and u̇ to
    /// TS2SetSolution, sets how the TS answers a failed step (see ts()), reads the PETSc options
    /// (TSSetFromOptions) and applies the active profile, with the PETSc options on top of it when
    /// it is the primary.
    ///
    /// \pre the densities are set (not checked; a zero density gives a zero M)
    void setup()
    {
        if (is_setup_)
            return;
        timer_.start("setup");

        solve::detail::prepare(*model_);
        solve::detail::require_capabilities(*model_, "DynamicAnalysis",
                                            {solve::Capability::mass, solve::Capability::time});

        // ── Initial state: what the program set, and the one of the problem for the rest ──
        if (!u_ || !v_) {
            petsc::OwnedUnknowns u_start = model_->make_vector();
            petsc::OwnedUnknowns v_start = model_->make_vector();
            if constexpr (solve::StateInitializing<ModelType>) {
                model_->initial_state(u_start, v_start);
            }
            if (!u_) {
                u_ = std::move(u_start);
            }
            if (!v_) {
                v_ = std::move(v_start);
            }
        }
        FALL_N_PETSC_CHECK(VecDuplicate(u_, r_.ptr()));

        // ── Mass matrix M ────────────────────────────────────────────
        M_ = model_->make_matrix();
        model_->assemble_M(M_);

        // ── Damping matrix C, when a damping is set ─────────────────
        assemble_damping();

        // ── Influence vectors of the base excitations ───────────────
        solve::prepare_excitation(*model_, M_);

        // ── Jacobian matrix J ────────────────────────────────────────
        K_eff_ = model_->make_matrix();

        // ── TS callbacks ─────────────────────────────────────────────
        ctx_ = {this, model_};

        FALL_N_PETSC_CHECK(TSSetI2Function(ts_, r_, I2Function, &ctx_));
        FALL_N_PETSC_CHECK(TSSetI2Jacobian(ts_, K_eff_, K_eff_, I2Jacobian, &ctx_));
        FALL_N_PETSC_CHECK(TSMonitorSet(ts_, Monitor, &ctx_, nullptr));

        // ── Initial solution ─────────────────────────────────────────
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_, v_));

        // ── PETSc options ────────────────────────────────────────────
        FALL_N_PETSC_CHECK(TSSetErrorIfStepFails(ts_, PETSC_FALSE));
        FALL_N_PETSC_CHECK(TSSetFromOptions(ts_));
        limit_rejections();
        install_stage_check();
        install_predictor();
        apply_profile();

        is_setup_ = true;
        timer_.stop("setup");
    }

private:
    /// Makes the TS fail at the first rejected step instead of cutting Δt by itself, when it has no
    /// adaptive scheme and the PETSc options give no number of rejections.
    void limit_rejections()
    {
        TSAdapt adapt{nullptr};
        FALL_N_PETSC_CHECK(TSGetAdapt(ts_, &adapt));
        PetscBool fixed = PETSC_FALSE;
        FALL_N_PETSC_CHECK(
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(adapt), TSADAPTNONE, &fixed));
        PetscBool given = PETSC_FALSE;
        PetscBool renamed = PETSC_FALSE; // the name of the option since PETSc 3.25
        FALL_N_PETSC_CHECK(PetscOptionsHasName(nullptr, nullptr, "-ts_max_reject", &given));
        FALL_N_PETSC_CHECK(
            PetscOptionsHasName(nullptr, nullptr, "-ts_max_step_rejections", &renamed));
        if (fixed == PETSC_TRUE && given == PETSC_FALSE && renamed == PETSC_FALSE) {
            FALL_N_PETSC_CHECK(TSSetMaxStepRejections(ts_, 0));
        }
    }

public:
    /// Sets the displacement u from a global vector, creating u if needed; it sets the model
    /// up first (Model::setup).
    ///
    /// Before setup() it is the initial displacement. After setup() it overwrites the live TS
    /// solution, without restarting the integrator.
    ///
    /// \param u0_global  global vector on the DM of the model [L], [rad]; copied, not owned
    void set_initial_displacement(petsc::Unknowns u0_global)
    {
        solve::detail::prepare(*model_);
        if (!u_) {
            u_ = model_->make_vector();
        }
        FALL_N_PETSC_CHECK(VecCopy(u0_global, u_));
    }

    /// Sets the velocity u̇ from a global vector, creating it if needed; as
    /// set_initial_displacement.
    ///
    /// \param v0_global  global vector on the DM of the model [L/T], [rad/T]; copied, not owned
    void set_initial_velocity(petsc::Unknowns v0_global)
    {
        solve::detail::prepare(*model_);
        if (!v_) {
            v_ = model_->make_vector();
        }
        FALL_N_PETSC_CHECK(VecCopy(v0_global, v_));
    }

    /// Advances one time step with TSStep and runs the post-step pipeline.
    ///
    /// Before the step it raises the maximum time of the TS to time() + 100 Δt, so that it does not
    /// block the step. A step whose first attempt fails goes through the other profiles and through
    /// halves (see the class description).
    ///
    /// \return true when the step converged; false when it failed and was undone
    /// \throws petsc::Error when a PETSc call fails, and at the first failed attempt when the
    ///         program or the options turned TSSetErrorIfStepFails on
    bool step()
    {
        setup();
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, time() + 100.0 * time_step()));
        open_step();
        if (attempt(start_.time, start_.time_step)) {
            accept_attempt();
        } else if (!rescue()) {
            return false;
        }
        post_step(num_steps(), time(), u_, v_);
        return true;
    }

    /// Advances until time() ≥ t_target with the director of set_director, if any.
    ///
    /// \return proceed when t_target is reached, pause or stop when the director returned it,
    ///         stop when a step failed. After pause, step_until resumes.
    solve::StepVerdict step_until(double t_target) { return step_until(t_target, director_); }

    /// Advances until time() ≥ t_target, evaluating director after every step.
    ///
    /// It calls step() while time() < t_target − 10⁻¹⁴. Each step() raises the TS maximum time
    /// past t_target, so the TS does not shorten the last step to end at t_target: the run ends
    /// at the first step whose time reaches t_target, which can pass it by less than one Δt.
    ///
    /// \param t_target  target time [T]
    /// \param director  director evaluated after every converged step; empty means none
    /// \return proceed when t_target is reached, the verdict of the director when it is not
    ///         proceed, stop when a step failed
    solve::StepVerdict step_until(double t_target, const solve::StepDirector<ModelType>& director)
    {
        setup();

        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, t_target));
        FALL_N_PETSC_CHECK(TSSetExactFinalTime(ts_, TS_EXACTFINALTIME_MATCHSTEP));

        while (time() < t_target - 1e-14) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }

            PetscInt sn;
            PetscReal t;
            Vec U_cur, V_cur;
            FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &sn));
            FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
            FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));

            // The director sees the converged step
            if (director) {
                solve::StepEvent ev{sn, static_cast<double>(t), petsc::Unknowns{U_cur},
                                    petsc::Unknowns{V_cur}};
                auto verdict = director(ev, *model_);
                if (verdict != solve::StepVerdict::proceed) {
                    return verdict;
                }
            }
        }
        return solve::StepVerdict::proceed;
    }

    /// Advances n time steps with the director of set_director, if any.
    ///
    /// \return proceed when the n steps converged and the director never stopped them
    solve::StepVerdict step_n(int n) { return step_n(n, director_); }

    /// Advances n time steps, evaluating director after every step.
    ///
    /// \param n         number of steps [-]
    /// \param director  director evaluated after every converged step; empty means none
    /// \return proceed after n steps, the verdict of the director when it is not proceed,
    ///         stop when a step failed
    solve::StepVerdict step_n(int n, const solve::StepDirector<ModelType>& director)
    {
        setup();

        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }

            PetscInt sn;
            PetscReal t;
            Vec U_cur, V_cur;
            FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &sn));
            FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
            FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));

            if (director) {
                solve::StepEvent ev{sn, static_cast<double>(t), petsc::Unknowns{U_cur},
                                    petsc::Unknowns{V_cur}};
                auto verdict = director(ev, *model_);
                if (verdict != solve::StepVerdict::proceed) {
                    return verdict;
                }
            }
        }
        return solve::StepVerdict::proceed;
    }

    /// Sets the time step Δt of the TS [T].
    void set_time_step(double dt) { FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt)); }

    /// Time step Δt of the TS [T].
    double time_step() const
    {
        PetscReal dt;
        FALL_N_PETSC_CHECK(TSGetTimeStep(ts_, &dt));
        return dt;
    }

    /// Sets the TS type, such as TSALPHA2. Only second-order types work, because the analysis
    /// registers only I2Function and I2Jacobian; PETSc sets the type up at the next step. With a
    /// type other than TSALPHA2 the analysis does not have the acceleration of the state, and
    /// restore() restarts the integrator.
    void set_integrator(TSType type)
    {
        FALL_N_PETSC_CHECK(TSSetType(ts_, type));
        has_a_ = false;
        if (is_setup_) {
            install_predictor();
        }
    }

    /// Sets the director that step_until(t) and step_n(n) use.
    void set_director(solve::StepDirector<ModelType> dir) { director_ = std::move(dir); }

    /// Chooses whether the post-step pipeline commits the material state
    /// (solve::CommitRule::automatic, the default) or leaves it to the caller, who commits
    /// through commit() (solve::CommitRule::manual).
    void set_commit_rule(solve::CommitRule rule)
    {
        commit_rule_ = (rule == solve::CommitRule::automatic);
    }
    /// Who commits the material state of an accepted step.
    [[nodiscard]] solve::CommitRule commit_rule() const noexcept
    {
        return commit_rule_ ? solve::CommitRule::automatic : solve::CommitRule::manual;
    }

    /// Chooses whether the post-step pipeline calls the observer's on_step and the monitor
    /// callback (solve::Notification::on, the default); on_start and on_end of solve() are not
    /// affected.
    void set_notifications(solve::Notification notification)
    {
        notify_ = (notification == solve::Notification::on);
    }

    /// Commits the current TS solution in the model: its displacement and the material state
    /// of every element are accepted together (Model::commit), with the prescribed values of
    /// the time of the TS.
    void commit()
    {
        Vec U_cur, V_cur;
        FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));
        PetscReal t = 0.0;
        FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
        model_->set_time(t);
        model_->commit(petsc::Unknowns{U_cur});
    }

    /// Copy of the state: u, u̇, ü, the model with its material state, time, step number and Δt.
    ///
    /// \return the checkpoint, which owns its copies; a vector not created yet stays empty
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint{.model = model_->checkpoint()};

        if (u_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_, checkpoint.displacement.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(u_, checkpoint.displacement));
        }

        if (v_) {
            FALL_N_PETSC_CHECK(VecDuplicate(v_, checkpoint.velocity.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(v_, checkpoint.velocity));
        }

        if (has_a_) {
            FALL_N_PETSC_CHECK(VecDuplicate(a_, checkpoint.acceleration.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(a_, checkpoint.acceleration));
        }

        checkpoint.time = time();
        checkpoint.step = num_steps();
        checkpoint.time_step = time_step();
        return checkpoint;
    }

    /// Puts back a state made by checkpoint().
    ///
    /// It reverts the material state, restores the model, copies u, u̇ and ü, hands u and u̇ to the
    /// TS, sets the TS time, step number and Δt, resets the converged reason, and sets the last
    /// processed step to the one before the checkpoint, so the next step is processed. The run
    /// that follows is the one that followed the checkpoint, bit by bit. A checkpoint made before
    /// the first step has no acceleration, and the integrator restarts from it (TSRestartStep) as
    /// it started then.
    ///
    /// \param checkpoint  copy taken from this analysis (not checked)
    void restore(const checkpoint_type& checkpoint)
    {
        setup();
        put_back(checkpoint);
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_, v_));
        FALL_N_PETSC_CHECK(TSSetTime(ts_, checkpoint.time));
        FALL_N_PETSC_CHECK(TSSetStepNumber(ts_, checkpoint.step));
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, checkpoint.time_step));
        FALL_N_PETSC_CHECK(TSSetConvergedReason(ts_, TS_CONVERGED_ITERATING));
        last_post_step_ = checkpoint.step - 1;
        last_post_time_ = checkpoint.time - checkpoint.time_step;
    }

    /// Writes a restart file at the converged steps, from which another run of the program goes on
    /// with resume().
    ///
    /// The checkpoints with which the analysis undoes a step stay in memory, with the file or
    /// without it. The file takes the place of the one of the write before only when it is
    /// complete, so a cut during a write leaves that one. It is written after the callbacks of the
    /// step, and only under solve::CommitRule::automatic.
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

    /// Goes on with the run of a restart file (set_restart).
    ///
    /// The program builds the same model and analysis as the one that wrote the file, and calls
    /// resume before the first step. The run then goes on from the time of the file, with solve or
    /// the single steps, and has the same bits as without the stop. On several ranks it differs by
    /// rounding, as any two runs do, when MUMPS factorizes:
    ///
    /// \code
    /// analysis.resume("quake.ckpt");
    /// analysis.solve({.end = 40.0, .dt = 0.005});
    /// \endcode
    ///
    /// The file holds the state and not the configuration, which is that of this program. The
    /// first step of solve hands the state of the file to the model and the callbacks again.
    ///
    /// \param path  path given to set_restart in the run that wrote the file
    /// \throws fall_n::Error of kind io when the file cannot be read, was cut, or is of another
    ///         analysis or problem
    void resume(const std::string& path)
        requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
    {
        setup();
        (void)solve::detail::restore_run(*this, solve::detail::comm_of(std::as_const(*model_)),
                                         restart_kind, path);
    }

    /// Integrates over a time span.
    ///
    /// It sets the TS time to span.start when given, logs the interval (util::Level::info),
    /// calls the observer's on_start, runs TSSolve (the TS monitor runs the post-step pipeline),
    /// logs the outcome (info, or warning when a step failed) and calls on_end. The time step is
    /// matched at span.end (TS_EXACTFINALTIME_MATCHSTEP). A step whose first attempt fails leaves
    /// TSSolve, goes through the other profiles and through halves (see the class description),
    /// and TSSolve goes on from its end.
    ///
    /// \param span  final time, time step and, optionally, initial time [T]
    /// \return true when every step converged; false when one failed, with the analysis and the
    ///         model at the last step that converged
    /// \throws petsc::Error when a PETSc call fails, and at the first failed attempt when the
    ///         program or the options turned TSSetErrorIfStepFails on; on_end is not called then
    bool solve(const solve::TimeSpan& span)
    {
        setup();

        if (span.start) {
            FALL_N_PETSC_CHECK(TSSetTime(ts_, *span.start));
        }
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, span.dt));
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, span.end));
        FALL_N_PETSC_CHECK(TSSetExactFinalTime(ts_, TS_EXACTFINALTIME_MATCHSTEP));

        PetscReal start_time = 0.0;
        FALL_N_PETSC_CHECK(TSGetTime(ts_, &start_time));
        util::info("DynamicAnalysis", "solving from t={:.6f} to t={:.6f}, dt={:.6e}",
                   static_cast<double>(start_time), span.end, span.dt);

        // ── Observer: on_start ───────────────────────────────────────
        if (observer_.on_start)
            observer_.on_start(*model_);

        timer_.start("solve");
        const bool completed = integrate(span.end);
        timer_.stop("solve");

        timer_.start("post");
        const auto level = completed ? util::Level::info : util::Level::warning;
        if (util::enabled(level)) {
            util::log(level, "DynamicAnalysis",
                      std::format("{} at t={:.6f} after {} steps",
                                  completed ? "COMPLETED" : "FAILED", time(),
                                  static_cast<int>(num_steps())));
        }

        // ── Observer: on_end ─────────────────────────────────────────
        if (observer_.on_end)
            observer_.on_end(*model_);
        timer_.stop("post");

        return completed;
    }

private:
    /// Runs TSSolve to the final time end, which the TS holds, and takes it up again after each
    /// step that rescue() completed.
    /// \return false when a step failed for good
    bool integrate(double end)
    {
        for (;;) {
            open_step();
            FALL_N_PETSC_CHECK(TSSolve(ts_, u_));
            if (ts_reason() >= 0) {
                return true;
            }
            if (!rescue()) {
                return false;
            }
            post_step(num_steps(), time(), u_, v_);
            const double left = end - time();
            if (left <= 1.0e-10 * start_.time_step) {
                return true;
            }
            FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, match_end(start_.time_step, left)));
        }
    }

public:
    /// Global displacement u, the TS solution; borrowed, null before setup().
    petsc::Unknowns solution() const { return u_; }
    /// Global velocity u̇; borrowed, null before setup().
    petsc::Unknowns velocity() const { return v_; }
    /// Mass matrix M; borrowed, null before setup().
    Mat mass_matrix() const { return M_; }
    /// Damping matrix C; borrowed, null without damping or before setup().
    Mat damping_matrix() const { return C_; }

    /// Kinetic energy ½ u̇ᵀ M u̇ of the current velocity [F·L]; 0 when u̇ or M does not exist.
    ///
    /// It is the convergence indicator of dynamic relaxation, where a held prescription is
    /// relaxed to static equilibrium.
    [[nodiscard]] double kinetic_energy() const
    {
        if (!v_ || !M_)
            return 0.0;
        Vec tmp = nullptr;
        FALL_N_PETSC_CHECK(VecDuplicate(v_, &tmp));
        FALL_N_PETSC_CHECK(MatMult(M_, v_, tmp));
        PetscScalar ke = 0.0;
        FALL_N_PETSC_CHECK(VecDot(v_, tmp, &ke));
        FALL_N_PETSC_CHECK(VecDestroy(&tmp));
        return 0.5 * PetscRealPart(ke);
    }

    /// Euclidean norm ‖u̇‖₂ of the current global velocity; 0 when it does not exist.
    [[nodiscard]] double velocity_norm() const
    {
        if (!v_)
            return 0.0;
        PetscReal n = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(v_, NORM_2, &n));
        return static_cast<double>(n);
    }

    /// Sets the velocity to zero, keeps the current displacement and restarts the integrator,
    /// so the next step starts from rest.
    ///
    /// It is the kinetic-damping move of dynamic relaxation: it removes the accumulated
    /// momentum that would otherwise overshoot the static equilibrium at load reversals.
    void reset_velocity()
    {
        setup();
        Vec U_cur = nullptr, V_cur = nullptr;
        FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));
        if (U_cur != u_)
            FALL_N_PETSC_CHECK(VecCopy(U_cur, u_));
        FALL_N_PETSC_CHECK(VecZeroEntries(v_));
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_, v_));
        FALL_N_PETSC_CHECK(TSRestartStep(ts_));
        has_a_ = false;
        holds_a_ = false;
    }

    /// Overwrites u with U_ext, sets the velocity to zero and restarts the integrator.
    ///
    /// A dynamic-relaxation driver uses it to start each increment from a predictor
    /// extrapolated along the degree-of-freedom trajectory, so that the relaxation stays on the
    /// continuous branch and does not settle on another equilibrium at load reversals.
    ///
    /// \param U_ext  global displacement on the DM of the model [L], [rad]; copied, not owned
    void set_displacement(petsc::Unknowns U_ext)
    {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(U_ext, u_));
        FALL_N_PETSC_CHECK(VecZeroEntries(v_));
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_, v_));
        FALL_N_PETSC_CHECK(TSRestartStep(ts_));
        has_a_ = false;
        holds_a_ = false;
    }

    /// Timers of the sections setup, solve and post, read only. The last one is the end of
    /// solve(): its closing message and on_end of the observer.
    const util::Timer& timer() const { return timer_; }
    /// Timers of the sections setup, solve and post.
    util::Timer& timer() { return timer_; }

    /// Current TS time [T].
    double time() const
    {
        PetscReal t;
        FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
        return t;
    }

    /// Current TS step number [-].
    PetscInt num_steps() const
    {
        PetscInt s;
        FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &s));
        return s;
    }

    /// State handed to the next analysis phase: u, u̇, time and step number.
    ///
    /// \return a Handoff whose vectors are borrowed from this analysis and valid while it lives
    solve::Handoff handoff() const
    {
        return solve::Handoff{
            .displacement = u_, .velocity = v_, .time = time(), .step = num_steps()};
    }

    /// Makes the TS on the communicator of the model, with its DM and the type TSALPHA2.
    ///
    /// \param model  the model; not owned, it must outlive the analysis. setup() and the
    ///               set_initial_* members set it up (Model::setup) when its caller has not.
    explicit DynamicAnalysis(ModelType& model) : model_{std::addressof(model)}
    {
        FALL_N_PETSC_CHECK(TSCreate(solve::detail::comm_of(std::as_const(model)), ts_.ptr()));
        if (const DM dm = solve::detail::dm_of(std::as_const(*model_)); dm != nullptr) {
            FALL_N_PETSC_CHECK(TSSetDM(ts_, dm));
        }

        // Default: generalized-α
        FALL_N_PETSC_CHECK(TSSetType(ts_, TSALPHA2));
    }

    /// An analysis needs a model.
    DynamicAnalysis() = delete;

    /// Destroys the owned TS, matrices and vectors.
    ~DynamicAnalysis() = default;

    // Neither copyable nor movable. setup() registers &ctx_ (which holds
    // `this`) as the context of the TS I2Function, I2Jacobian and monitor.
    // Build the analysis in place from the model.
    DynamicAnalysis(const DynamicAnalysis&) = delete;
    DynamicAnalysis& operator=(const DynamicAnalysis&) = delete;
    DynamicAnalysis(DynamicAnalysis&&) = delete;
    DynamicAnalysis& operator=(DynamicAnalysis&&) = delete;
};

} // namespace fall_n
