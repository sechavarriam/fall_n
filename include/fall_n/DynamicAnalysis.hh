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
#include <vector>
#include <map>
#include <memory>
#include <string>

#include <petscts.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/util/log.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/solve/Damping.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/TimeSpan.hh>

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
/// \tparam ModelType  model that the analysis integrates, a Model; its element type, space,
///                    dimension and DOF count fix the analysis
template <typename ModelType>
class DynamicAnalysis {
private:
    static constexpr auto dim = ModelType::dim; ///< spatial dimension of the model

public:
    using model_type = ModelType;                          ///< model type, ModelType
    using element_type = typename ModelType::element_type; ///< element type of the model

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
        typename ModelType::checkpoint_type model{}; ///< copy of the model and its material state
        petsc::OwnedUnknowns displacement{};         ///< copy of u; empty when u did not exist
        petsc::OwnedUnknowns velocity{};             ///< copy of u̇; empty when u̇ did not exist
        double time{0.0};                            ///< TS time [T]
        PetscInt step{0};                            ///< TS step number [-]
        double time_step{0.0};                       ///< TS time step Δt [T]
    };

    using checkpoint_type = Checkpoint; ///< checkpoint type of the Checkpointable concept

private:
    /// Context of the TS callbacks, registered with the address of ctx_.
    struct Context {
        DynamicAnalysis* self; ///< the analysis
        ModelType* model;      ///< its model
    };
    Context ctx_{}; ///< context of the TS callbacks; filled by setup()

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
    void apply_profile()
    {
        SNES snes{nullptr};
        FALL_N_PETSC_CHECK(TSGetSNES(ts_, &snes));
        if (snes != nullptr) {
            active_profile().write(snes);
            if (profile_index() == 0) {
                solve::detail::apply_user_options(snes);
            }
        }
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
        model->set_time(t);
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

    /// TS monitor callback: reads u and u̇ of the TS (TS2GetSolution) and runs post_step.
    static PetscErrorCode Monitor(TS ts, PetscInt step, PetscReal t, Vec U, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard([&] {
            auto* self = static_cast<Context*>(ctx_ptr)->self;
            Vec V;
            FALL_N_PETSC_CHECK(TS2GetSolution(ts, &U, &V));
            self->post_step(step, t, petsc::Unknowns{U}, petsc::Unknowns{V});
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
    /// notifications are on, calls the on_step of the observer and then the monitor callback.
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
    }

    /// Assembles the initial stiffness K_0 into a matrix of the model (Model::make_matrix).
    ///
    /// Model::assemble_K sums the linear stiffness K_e of every element, built at u = 0 with the
    /// tangent D₀ of the virgin material and no history. K_0 is therefore the stiffness of the
    /// structure before any preload, also when a gravity preload was committed before setup(),
    /// and it holds no geometric stiffness K_σ.
    void assemble_K_0()
    {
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
    /// (TSAlpha2SetRadius, TSSetErrorIfStepFails, ...).
    TS ts() const { return ts_; }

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

    /// Sets the mass density ρ of every element (Model::set_density).
    ///
    /// \param rho  mass density [M/L³]
    /// \pre called before setup(), which assembles M once (not checked)
    void set_density(double rho) { model_->set_density(rho); }

    /// Sets the mass density per physical group (Model::set_density).
    ///
    /// \param density_map      physical-group name → ρ [M/L³]
    /// \param default_density  ρ of the elements whose group is not in the map, or that have
    ///                         no group [M/L³]
    /// \pre called before setup() (not checked)
    /// \throws fall_n::Error of kind usage when density_map has entries and the elements do not
    ///         name their group (elem::Grouped)
    void set_density(const std::map<std::string, double>& density_map, double default_density = 0.0)
    {
        model_->set_density(density_map, default_density);
    }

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
        if (model_->has_damping()) {
            if (!K0_) {
                assemble_K_0();
            }
            if (!C_) {
                C_ = model_->make_matrix();
            }
            solve::assemble_damping(*model_, M_, K0_, C_);
        }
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
    /// It sets the model up (Model::setup, which does nothing when it has run), creates u and
    /// u̇ at zero unless set_initial_* made them, assembles M (Model::assemble_M), assembles
    /// K_0 and C when the model has a damping, lends M to the model for the influence vectors of
    /// its base excitations,
    /// creates J, registers the TS callbacks with the context ctx_, hands u and u̇ to
    /// TS2SetSolution, reads the PETSc options (TSSetFromOptions) and applies the active
    /// profile, with the PETSc options on top of it when it is the primary.
    ///
    /// \pre the densities are set (not checked; a zero density gives a zero M)
    void setup()
    {
        if (is_setup_)
            return;
        timer_.start("setup");

        model_->setup();
        DM dm = model_->dm();

        // ── Vectors, unless set_initial_conditions made them ──
        if (!u_) {
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, u_.ptr()));
            FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
        }
        if (!v_) {
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v_.ptr()));
            FALL_N_PETSC_CHECK(VecSet(v_, 0.0));
        }
        FALL_N_PETSC_CHECK(VecDuplicate(u_, r_.ptr()));

        // ── Mass matrix M ────────────────────────────────────────────
        M_ = model_->make_matrix();
        model_->assemble_M(M_);

        // ── Damping matrix C, when a damping is set ─────────────────
        if (model_->has_damping()) {
            // The damping takes the initial stiffness K_0
            if (!K0_)
                assemble_K_0();

            C_ = model_->make_matrix();
            solve::assemble_damping(*model_, M_, K0_, C_);
        }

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
        FALL_N_PETSC_CHECK(TSSetFromOptions(ts_));
        apply_profile();

        is_setup_ = true;
        timer_.stop("setup");
    }

    /// Sets the displacement u from a global vector, creating u if needed; it sets the model
    /// up first (Model::setup).
    ///
    /// Before setup() it is the initial displacement. After setup() it overwrites the live TS
    /// solution, without restarting the integrator.
    ///
    /// \param u0_global  global vector on the DM of the model [L], [rad]; copied, not owned
    void set_initial_displacement(petsc::Unknowns u0_global)
    {
        model_->setup();
        if (!u_) {
            DM dm = model_->dm();
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, u_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(u0_global, u_));
    }

    /// Sets the velocity u̇ from a global vector, creating it if needed; as
    /// set_initial_displacement.
    ///
    /// \param v0_global  global vector on the DM of the model [L/T], [rad/T]; copied, not owned
    void set_initial_velocity(petsc::Unknowns v0_global)
    {
        model_->setup();
        if (!v_) {
            DM dm = model_->dm();
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(v0_global, v_));
    }

    /// Sets u and u̇ from the initial conditions of a pattern; it sets the model up first
    /// (Model::setup).
    ///
    /// Both vectors are zeroed; Pattern::fill_initial writes the listed nodes in local vectors,
    /// which are scattered to u and u̇ (INSERT_VALUES), so values at constrained degrees of
    /// freedom drop out.
    ///
    /// \param bcs  the pattern; only read during the call
    void set_initial_conditions(const bc::Pattern<dim>& bcs)
    {
        model_->setup();
        DM dm = model_->dm();

        if (!u_)
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, u_.ptr()));
        if (!v_)
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v_.ptr()));
        FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
        FALL_N_PETSC_CHECK(VecSet(v_, 0.0));

        // Write the initial conditions in local space, then scatter to global
        petsc::DMLocalVector u_lease{dm};
        petsc::DMLocalVector v_lease{dm};
        const petsc::DofField u_local = u_lease;
        const petsc::DofField v_local = v_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(VecSet(v_local, 0.0));

        bcs.fill_initial(u_local, v_local, *model_);

        petsc::to_unknowns(dm, u_local, INSERT_VALUES, u_);
        petsc::to_unknowns(dm, v_local, INSERT_VALUES, v_);
    }

    /// Advances one time step with TSStep and runs the post-step pipeline.
    ///
    /// Before the step it resets the converged reason of the TS, allows one more step and
    /// raises the maximum time to time() + 100 Δt, so that neither limit blocks the step. After
    /// it, it runs post_step on the state the TS holds, whatever the outcome; post_step skips a
    /// step it has already processed.
    ///
    /// \return true when the converged reason of the TS is not negative
    /// \throws petsc::Error when the step fails and the TS stops on failed steps
    ///         (TSSetErrorIfStepFails, on by default in PETSc); with that option off, a failed
    ///         step returns false
    bool step()
    {
        setup();

        // TSStep needs a step budget and does not advance a TS whose reason is already
        // converged (from an earlier step): reset the reason, allow one more step and keep
        // the maximum time out of the way.
        FALL_N_PETSC_CHECK(TSSetConvergedReason(ts_, TS_CONVERGED_ITERATING));
        FALL_N_PETSC_CHECK(TSSetMaxSteps(ts_, num_steps() + 1));
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, time() + 100.0 * time_step()));
        FALL_N_PETSC_CHECK(TSStep(ts_));

        PetscInt sn;
        PetscReal t;
        Vec U_cur, V_cur;
        FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &sn));
        FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
        FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));
        post_step(sn, static_cast<double>(t), petsc::Unknowns{U_cur}, petsc::Unknowns{V_cur});

        TSConvergedReason reason;
        FALL_N_PETSC_CHECK(TSGetConvergedReason(ts_, &reason));

        // TS_CONVERGED_ITS (maximum steps reached) is expected, since the
        // budget was one step; only a negative reason is a divergence.
        return (reason >= 0);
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
    /// registers only I2Function and I2Jacobian; PETSc sets the type up at the next step.
    void set_integrator(TSType type) { FALL_N_PETSC_CHECK(TSSetType(ts_, type)); }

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

    /// Copy of the state: u, u̇, the model with its material state, time, step number and Δt.
    ///
    /// \return the checkpoint, which owns its copies; a vector not created yet stays empty
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint;

        if (u_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_, checkpoint.displacement.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(u_, checkpoint.displacement));
        }

        if (v_) {
            FALL_N_PETSC_CHECK(VecDuplicate(v_, checkpoint.velocity.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(v_, checkpoint.velocity));
        }

        checkpoint.model = model_->checkpoint();
        checkpoint.time = time();
        checkpoint.step = num_steps();
        checkpoint.time_step = time_step();
        return checkpoint;
    }

    /// Puts back a state made by checkpoint() and restarts the integrator from it.
    ///
    /// It reverts the material state, restores the model, copies u and u̇, hands them to the TS,
    /// sets the TS time, step number and Δt, resets the converged reason, calls TSRestartStep,
    /// and sets the last processed step to the one before the checkpoint, so the next step is
    /// processed.
    ///
    /// \param checkpoint  copy taken from this analysis (not checked)
    void restore(const checkpoint_type& checkpoint)
    {
        setup();
        model_->revert();
        model_->restore(checkpoint.model);

        if (checkpoint.displacement && u_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.displacement, u_));
        }

        if (checkpoint.velocity && v_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.velocity, v_));
        }

        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_, v_));
        FALL_N_PETSC_CHECK(TSSetTime(ts_, checkpoint.time));
        FALL_N_PETSC_CHECK(TSSetStepNumber(ts_, checkpoint.step));
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, checkpoint.time_step));
        FALL_N_PETSC_CHECK(TSSetConvergedReason(ts_, TS_CONVERGED_ITERATING));
        FALL_N_PETSC_CHECK(TSRestartStep(ts_));
        last_post_step_ = checkpoint.step - 1;
        last_post_time_ = checkpoint.time - checkpoint.time_step;
    }

    /// Integrates over a time span.
    ///
    /// It sets the TS time to span.start when given, logs the interval (util::Level::info),
    /// calls the observer's on_start, runs TSSolve (the TS monitor runs the post-step pipeline),
    /// logs the outcome (info, or warning when the TS diverged), writes the final u + u_D into
    /// the model and calls on_end. The time step is matched at span.end
    /// (TS_EXACTFINALTIME_MATCHSTEP).
    ///
    /// \param span  final time, time step and, optionally, initial time [T]
    /// \return true when the converged reason of the TS is not negative
    /// \throws petsc::Error when a step fails and the TS stops on failed steps (the PETSc
    ///         default); on_end is not called then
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
        FALL_N_PETSC_CHECK(TSSolve(ts_, u_));
        timer_.stop("solve");

        TSConvergedReason reason;
        FALL_N_PETSC_CHECK(TSGetConvergedReason(ts_, &reason));

        PetscInt steps;
        PetscReal final_time;
        FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &steps));
        FALL_N_PETSC_CHECK(TSGetTime(ts_, &final_time));

        const auto level = (reason >= 0) ? util::Level::info : util::Level::warning;
        if (util::enabled(level)) {
            util::log(level, "DynamicAnalysis",
                      std::format("{} at t={:.6f} after {} steps (reason={})",
                                  (reason >= 0) ? "COMPLETED" : "DIVERGED",
                                  static_cast<double>(final_time), static_cast<int>(steps),
                                  static_cast<int>(reason)));
        }

        // Every converged step is already in the model. The state at which a run diverged is
        // not an accepted one: it stays as the trial displacement of the model.
        timer_.start("post");
        if (reason < 0) {
            model_->set_trial(u_);
        }
        timer_.stop("post");

        // ── Observer: on_end ─────────────────────────────────────────
        if (observer_.on_end)
            observer_.on_end(*model_);

        return (reason >= 0);
    }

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
    }

    /// Timers of the sections setup, solve and post, read only.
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

    /// Values of all degrees of freedom of one node in the current u, prescribed values
    /// included.
    ///
    /// \param node_id  id of the node, the key of Domain::node(id)
    /// \return one value per degree of freedom of the node, in node order [L], [rad]
    std::vector<double> nodal_displacement(std::size_t node_id) const
    {
        DM dm = model_->dm();
        petsc::DMLocalVector u_lease{dm};
        const petsc::DofField u_local = u_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        petsc::to_dof_field(dm, u_, INSERT_VALUES, u_local);
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

        const auto& node = model_->domain().node(node_id);
        auto num_dofs = node.num_dofs();
        std::vector<double> u(num_dofs);
        std::vector<PetscInt> idx(node.dofs().begin(), node.dofs().end());
        FALL_N_PETSC_CHECK(
            VecGetValues(u_local, static_cast<PetscInt>(num_dofs), idx.data(), u.data()));

        return u;
    }

    /// State handed to the next analysis phase: u, u̇, time and step number.
    ///
    /// \return a Handoff whose vectors are borrowed from this analysis and valid while it lives
    solve::Handoff handoff() const
    {
        return solve::Handoff{
            .displacement = u_, .velocity = v_, .time = time(), .step = num_steps()};
    }

    /// Makes the TS on PETSC_COMM_WORLD with the DM of the model and the type TSALPHA2.
    ///
    /// \param model  the model; not owned, it must outlive the analysis. setup() and the
    ///               set_initial_* members set it up (Model::setup) when its caller has not.
    explicit DynamicAnalysis(ModelType& model) : model_{std::addressof(model)}
    {
        FALL_N_PETSC_CHECK(TSCreate(PETSC_COMM_WORLD, ts_.ptr()));
        FALL_N_PETSC_CHECK(TSSetDM(ts_, model_->dm()));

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
