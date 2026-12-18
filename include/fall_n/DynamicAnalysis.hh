#pragma once

/// \file
/// fall_n::DynamicAnalysis, the implicit dynamic analysis on PETSc TS: it integrates
/// M ü + C u̇ + f_int(u) = f_ext(t) − Σ M ĝ_dir a_g(t) with the second-order TS interface, by
/// default with the generalized-α method of Chung and Hulbert (TSALPHA2), with viscous damping
/// from solve::Damping (Rayleigh C = a₀ M + a₁ K_0), uniform base excitations, observers, step
/// directors and checkpoints [PETScUsersManual2026], [Hughes2000_FEMlinearStaticDynamic].

#include <cstddef>
#include <cstdio>
#include <format>
#include <functional>
#include <limits>
#include <vector>
#include <map>
#include <stdexcept>
#include <string>

#include <petscts.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/util/Log.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/util/parallel_for.hh>
#include <fall_n/solve/Route.hh>
#include <fall_n/solve/Damping.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>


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
/// material and kinematic nonlinearity enter unchanged. The nodal loads of Model::loads() do
/// not enter: f_ext comes only from set_force_function or set_pattern.
///
/// M is assembled once in setup(). When a damping is set, C is assembled once in setup() from
/// M and the initial stiffness K_0 and stays constant; Rayleigh damping gives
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
/// Two ways to run. The batch solve() calls TSSolve, and the TS monitor runs the post-step
/// pipeline after each step. The single-step API (step, step_to, step_n) calls TSStep and runs
/// the pipeline itself. The pipeline writes u into the model, commits the material state when
/// the commit rule is on and notifies the observer and the monitor callback.
///
/// Every member that calls PETSc throws petsc::Error when a call fails, and raises again an
/// exception thrown inside a TS callback (FALL_N_PETSC_CHECK).
///
/// \tparam Space            constitutive space of the model, Model::space_type
/// \tparam KinematicPolicy  kinematic formulation of the default element, kin::SmallStrain by
///                          default; not read when ElementType is given
/// \tparam ndof             degrees of freedom per node of the model, Space::dim by default
/// \tparam ElementType      element type of the model, elem::Continuum<Space, KinematicPolicy>
///                          by default; the analysis solves Model<ElementType, Space, ndof>
template <typename Space,
          typename KinematicPolicy = kin::SmallStrain,
          std::size_t ndof = Space::dim,
          typename ElementType = elem::Continuum<Space, KinematicPolicy>>
class DynamicAnalysis {
public:
    /// Tag type of the analysis route, implicit second-order dynamics.
    using analysis_route_tag =
        solve::AnalysisRouteTag<solve::AnalysisRouteKind::implicit_second_order_dynamics>;
    /// Kind of the analysis route, AnalysisRouteKind::implicit_second_order_dynamics.
    static constexpr solve::AnalysisRouteKind analysis_route_kind =
        solve::AnalysisRouteKind::implicit_second_order_dynamics;
    /// Support record of the route: support level, evidence level and capability flags.
    static constexpr solve::AnalysisRouteAuditScope analysis_route_audit_scope =
        solve::canonical_analysis_route_audit_scope(analysis_route_kind);

private:
    using ModelT = Model<ElementType, Space, ndof>;  ///< model type
    static constexpr auto dim = ModelT::dim;          ///< spatial dimension of the model

public:
    using model_type = ModelT;                             ///< model type the analysis solves
    using element_type = typename ModelT::element_type;   ///< element type of the model

private:

    ModelT* model_{nullptr};  ///< the model; not owned, it must outlive the analysis
    petsc::OwnedTS ts_{};     ///< the TS on the DM of the model, made by the constructor; owned

    petsc::OwnedMat M_{};      ///< mass matrix M, assembled once in setup(); owned
    /// Damping matrix C, assembled in setup() when a damping is set, null otherwise; owned.
    petsc::OwnedMat C_{};
    /// Jacobian J = K_T(u) + v C + a M, refilled by every I2Jacobian call; owned.
    petsc::OwnedMat K_eff_{};
    /// Initial stiffness K_0 at u = 0 with the virgin tangent D₀, input of the damping; owned.
    petsc::OwnedMat K0_{};

    petsc::OwnedVec u_{};      ///< global displacement u, the TS solution vector [L], [rad]
    petsc::OwnedVec v_{};      ///< global velocity u̇, the TS time-derivative vector [L/T], [rad/T]
    petsc::OwnedVec r_{};      ///< residual vector registered with TSSetI2Function
    petsc::OwnedVec f_ext_{};  ///< work vector for f_ext(t) [F]

    bool is_setup_{false};  ///< true after setup(); setup() then returns at once

    util::Timer timer_;  ///< wall-clock timers of the sections setup, solve and post

    /// External force: evaluator(t, f_ext_global) writes f_ext(t) [F] into the global vector,
    /// which the residual zeroes before the call.
    using ForceEvaluator = std::function<void(double t, Vec f_ext_global)>;
    ForceEvaluator force_evaluator_;  ///< external force; empty means f_ext = 0

    /// Prescribed values: evaluator(t) writes u_D(t) into Model::prescribed().
    using PrescribedEvaluator = std::function<void(double t)>;
    /// Prescribed values; empty keeps the values that Model::prescribed() holds.
    PrescribedEvaluator prescribed_evaluator_;

    solve::Damping damping_;  ///< damping callable; empty means no damping and no C

    /// Callback after each converged step: callback(step, t, u, u̇) with borrowed global vectors.
    using MonitorCallback = std::function<void(PetscInt step, double t, Vec u, Vec v)>;
    MonitorCallback monitor_callback_;  ///< monitor callback; empty means none

    /// Displacement-dependent residual term: hook(u_local, residual_global, dm) adds its forces
    /// into the global residual. It carries the penalty coupling of embedded bars to the host
    /// and of end caps; without it an embedded bar is uncoupled in dynamics.
    using InternalResidualHook =
        std::function<void(Vec u_local, Vec residual_global, DM dm)>;
    /// Tangent of the residual hook: hook(u_local, jacobian, dm) adds its entries into J.
    using InternalJacobianHook =
        std::function<void(Vec u_local, Mat jacobian, DM dm)>;
    InternalResidualHook residual_hook_;  ///< residual hook; empty means none
    InternalJacobianHook jacobian_hook_;  ///< Jacobian hook; empty means none

    solve::detail::Callbacks<ModelT> observer_;  ///< observer; empty members are skipped

    solve::StepDirector<ModelT> director_;  ///< director of step_to and step_n; empty means none

    /// Step and time of the last run of the post-step pipeline. A second report of the same
    /// converged step (by the TS monitor and the single-step API) is skipped.
    PetscInt last_post_step_{-1};
    double   last_post_time_{-std::numeric_limits<double>::infinity()};  ///< see last_post_step_
    bool     commit_rule_{true};  ///< true: the post-step pipeline commits the material state
    bool     notify_{true};       ///< true: the post-step pipeline notifies observer and monitor
    /// Declared nonlinear solve profiles of the SNES inside TS; empty means the defaults.
    std::vector<solve::Profile> profiles_{};
    std::size_t profile_index_{0};  ///< requested index of the active profile, clamped when read

    /// One uniform base excitation, from bc::UniformExcitation.
    struct GroundMotion {
        /// Index of the degree of freedom within each node: 0 = x, 1 = y, 2 = z.
        std::size_t direction;
        bc::TimeFunction acceleration;  ///< ground acceleration a_g(t) [L/T²]
        petsc::OwnedVec influence;      ///< M ĝ_dir, built by setup_excitation()
    };
    std::vector<GroundMotion> ground_motions_;  ///< base excitations, in the order they were set

public:
    /// Copy of the state of the analysis, made by checkpoint() and put back by restore().
    struct Checkpoint {
        typename ModelT::checkpoint_type model{};  ///< copy of the model and its material state
        petsc::OwnedVec displacement{};  ///< copy of u; empty when u did not exist
        petsc::OwnedVec velocity{};      ///< copy of u̇; empty when u̇ did not exist
        double   time{0.0};       ///< TS time [T]
        PetscInt step{0};         ///< TS step number [-]
        double   time_step{0.0};  ///< TS time step Δt [T]
    };

    using checkpoint_type = Checkpoint;  ///< checkpoint type of the Checkpointable concept

private:


    /// Context of the TS callbacks, registered with the address of ctx_.
    struct Context {
        DynamicAnalysis* self;   ///< the analysis
        ModelT*          model;  ///< its model

        // Scratch buffers of the element assembly, one entry per element. They are resized
        // when needed and keep their capacity across TS steps.
        std::vector<Eigen::VectorXd> u_e{};  ///< element DOF values
        std::vector<Eigen::VectorXd> f_e{};  ///< element internal forces
        std::vector<Eigen::MatrixXd> K_e{};  ///< element tangent stiffnesses K_T
    };
    Context ctx_{};  ///< context of the TS callbacks; filled by setup()

    /// Declared profiles, or the default list (Newton with backtracking) when none is declared.
    [[nodiscard]] const std::vector<solve::Profile>&
    active_profiles() const noexcept
    {
        return solve::detail::active_profiles(profiles_);
    }

    /// Profile at profile_index_, clamped to the last one.
    [[nodiscard]] const solve::Profile&
    active_profile() const noexcept
    {
        return solve::detail::select_profile(
            profiles_,
            profile_index_);
    }

    /// Applies the active profile to the SNES of the TS.
    void apply_profile()
    {
        SNES snes{nullptr};
        FALL_N_PETSC_CHECK(TSGetSNES(ts_, &snes));
        if (snes != nullptr) {
            fall_n::apply_nonlinear_solve_profile(
                snes,
                active_profile());
        }
    }


    /// SNES of the implicit stage of ts, or nullptr when ts is null or has none.
    [[nodiscard]] static SNES stage_snes_(TS ts) noexcept
    {
        SNES snes = nullptr;
        if (ts == nullptr || TSGetSNES(ts, &snes) != PETSC_SUCCESS) {
            return nullptr;
        }
        return snes;
    }

    /// TS residual callback: F(t, u, u̇, ü), see assemble_residual_.
    ///
    /// A trial state outside a material's domain (util::DomainError) is reported to the SNES of
    /// the stage as a function domain error; any other exception is kept and raised again by
    /// the FALL_N_PETSC_CHECK around the TS call (petsc::guard).
    static PetscErrorCode I2Function(
        TS ts, PetscReal t,
        Vec U, Vec Udot, Vec Uddot,
        Vec F, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(stage_snes_(ts), [&] {
            assemble_residual_(static_cast<Context*>(ctx_ptr), t, U, Udot, Uddot, F);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles F = f_int(u) + hook + M ü + C u̇ − f_ext(t) + Σ a_g(t) M ĝ_dir into F.
    ///
    /// f_int is evaluated at the local displacement u + u_D(t), with u_D the prescribed values
    /// after the prescribed evaluator has run for time t. The element forces are computed in
    /// parallel (util::parallel_for) between a sequential gather and a sequential scatter.
    static void assemble_residual_(Context* ctx, PetscReal t,
                                   Vec U, Vec Udot, Vec Uddot, Vec F)
    {
        auto* self  = ctx->self;
        auto* model = ctx->model;
        DM    dm    = model->dm();

        // ── 1. f_int(u) ─────────────────────────────────────────────
        //  The local vectors go back to the DM also when a material update
        //  throws.

        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, U, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, U, INSERT_VALUES, u_local));

        // Add the prescribed values u_D(t)
        if (self->prescribed_evaluator_) {
            self->prescribed_evaluator_(t);
        }
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model->prescribed()));

        const auto num_elems = model->elements().size();

        // Scratch buffers kept across calls
        auto& elem_dofs = ctx->u_e;
        auto& elem_f    = ctx->f_e;
        elem_dofs.resize(num_elems);
        elem_f   .resize(num_elems);

        // Gather the element DOFs (sequential)
        for (std::size_t e = 0; e < num_elems; ++e) {
            elem_dofs[e] = model->elements()[e].gather(u_local);
        }

        // Element internal forces (parallel)
        util::parallel_for(num_elems, [&](std::size_t e) {
            elem_f[e] = model->elements()[e].internal_force(elem_dofs[e]);
        });

        // Scatter into a local vector (sequential)
        petsc::DMLocalVector f_int_local_lease{dm};
        Vec f_int_local = f_int_local_lease;
        FALL_N_PETSC_CHECK(VecSet(f_int_local, 0.0));

        for (std::size_t e = 0; e < num_elems; ++e) {
            const auto& dofs = model->elements()[e].dofs();
            FALL_N_PETSC_CHECK(VecSetValues(f_int_local, static_cast<PetscInt>(dofs.size()),
                         dofs.data(), elem_f[e].data(), ADD_VALUES));
        }

        // F = f_int
        FALL_N_PETSC_CHECK(VecSet(F, 0.0));
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, f_int_local, ADD_VALUES, F));

        // ── 1b. F += penalty coupling forces (bar to host, end caps) ──
        //  Required: without them an embedded bar is uncoupled.
        if (self->residual_hook_) {
            self->residual_hook_(u_local, F, dm);
            FALL_N_PETSC_CHECK(VecAssemblyBegin(F));
            FALL_N_PETSC_CHECK(VecAssemblyEnd(F));
        }

        // ── 2. F += M ü ─────────────────────────────────────────────
        FALL_N_PETSC_CHECK(MatMultAdd(self->M_, Uddot, F, F));

        // ── 3. F += C u̇, when there is damping ──────────────────────
        if (self->C_) {
            FALL_N_PETSC_CHECK(MatMultAdd(self->C_, Udot, F, F));
        }

        // ── 4. F −= f_ext(t), in the work vector f_ext_ ─────────────
        if (self->force_evaluator_) {
            FALL_N_PETSC_CHECK(VecSet(self->f_ext_, 0.0));
            self->force_evaluator_(t, self->f_ext_);
            FALL_N_PETSC_CHECK(VecAXPY(F, -1.0, self->f_ext_));
        }

        // ── 5. F += a_g(t) M ĝ_dir: the load −M ĝ_dir a_g(t) moved to the left side ──
        for (const auto& gm : self->ground_motions_) {
            double ag = gm.acceleration(t);
            // influence already holds M ĝ_dir
            FALL_N_PETSC_CHECK(VecAXPY(F, ag, gm.influence));
        }
    }


    /// TS Jacobian callback: J = K_T(u) + v C + a M, see assemble_jacobian_.
    ///
    /// A util::DomainError is reported to the SNES of the stage as a Jacobian domain error,
    /// after J and P are assembled; any other exception is kept and raised again (petsc::guard).
    static PetscErrorCode I2Jacobian(
        TS ts, PetscReal t,
        Vec U, Vec /*Udot*/, Vec /*Uddot*/,
        PetscReal v, PetscReal a,
        Mat J_mat, Mat P_mat, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard(stage_snes_(ts), J_mat, P_mat, [&] {
            assemble_jacobian_(static_cast<Context*>(ctx_ptr), t, U, v, a, J_mat);
        });
        PetscFunctionReturn(status);
    }

    /// Assembles J = K_T(u) + a M + v C, then the tangent of the Jacobian hook, into J_mat.
    ///
    /// K_T is the element tangent stiffness at the local displacement u + u_D(t). J_mat is also
    /// the preconditioner matrix: setup() registers K_eff_ for both.
    ///
    /// \param v  shift ∂u̇/∂u of the integrator [1/T]
    /// \param a  shift ∂ü/∂u of the integrator [1/T²]
    static void assemble_jacobian_(Context* ctx, PetscReal t, Vec U,
                                   PetscReal v, PetscReal a, Mat J_mat)
    {
        auto* self  = ctx->self;
        auto* model = ctx->model;
        DM    dm    = model->dm();

        // ── 1. Tangent stiffness K_T(u) ─────────────────────────────

        FALL_N_PETSC_CHECK(MatZeroEntries(J_mat));

        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, U, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, U, INSERT_VALUES, u_local));

        if (self->prescribed_evaluator_) {
            self->prescribed_evaluator_(t);
        }
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model->prescribed()));

        const auto num_elems = model->elements().size();

        // Scratch buffers kept across calls
        auto& elem_dofs = ctx->u_e;
        auto& elem_K    = ctx->K_e;
        elem_dofs.resize(num_elems);
        elem_K   .resize(num_elems);

        // Gather the element DOFs (sequential)
        for (std::size_t e = 0; e < num_elems; ++e) {
            elem_dofs[e] = model->elements()[e].gather(u_local);
        }

        // Element tangent stiffnesses (parallel)
        util::parallel_for(num_elems, [&](std::size_t e) {
            elem_K[e] = model->elements()[e].K_T(elem_dofs[e]);
        });

        // Add into the PETSc matrix (sequential)
        for (std::size_t e = 0; e < num_elems; ++e) {
            const auto& dofs = model->elements()[e].dofs();
            FALL_N_PETSC_CHECK(petsc::add_matrix(J_mat, dofs, elem_K[e]));
        }

        FALL_N_PETSC_CHECK(MatAssemblyBegin(J_mat, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(J_mat, MAT_FINAL_ASSEMBLY));

        // ── 2. J += a M and J += v C (base pattern, before the coupling) ──
        //  SUBSET_NONZERO_PATTERN: after the first iteration J keeps the bar-to-host
        //  nonzeros of the coupling, of which the patterns of M and C are a subset;
        //  SAME_NONZERO_PATTERN would fail.
        FALL_N_PETSC_CHECK(MatAXPY(J_mat, a, self->M_, SUBSET_NONZERO_PATTERN));
        if (self->C_) {
            FALL_N_PETSC_CHECK(MatAXPY(J_mat, v, self->C_, SUBSET_NONZERO_PATTERN));
        }

        // ── 3. J += tangent of the penalty coupling (bar to host, end caps) ──
        //  Added last: it brings bar-to-host nonzeros outside the patterns of M and C,
        //  so adding it before step 2 would break the MatAXPY calls.
        if (self->jacobian_hook_) {
            self->jacobian_hook_(u_local, J_mat, dm);
            FALL_N_PETSC_CHECK(MatAssemblyBegin(J_mat, MAT_FINAL_ASSEMBLY));
            FALL_N_PETSC_CHECK(MatAssemblyEnd(J_mat, MAT_FINAL_ASSEMBLY));
        }
    }


    /// TS monitor callback: reads u and u̇ of the TS (TS2GetSolution) and runs post_step.
    static PetscErrorCode Monitor(
        TS ts, PetscInt step, PetscReal t, Vec U, void* ctx_ptr)
    {
        PetscFunctionBeginUser;
        const PetscErrorCode status = petsc::guard([&] {
            auto* self = static_cast<Context*>(ctx_ptr)->self;
            Vec V;
            FALL_N_PETSC_CHECK(TS2GetSolution(ts, &U, &V));
            self->post_step(step, t, U, V);
        });
        PetscFunctionReturn(status);
    }

    /// Writes the full displacement u + u_D into Model::displacement(): scatters the global U to
    /// a local vector and adds Model::prescribed().
    void sync_model(Vec U) {
        DM dm = model_->dm();

        Vec scratch;
        DMGetLocalVector(dm, &scratch);
        VecSet(scratch, 0.0);
        FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, U, INSERT_VALUES, scratch));
        FALL_N_PETSC_CHECK(DMGlobalToLocalEnd  (dm, U, INSERT_VALUES, scratch));

        VecAXPY(scratch, 1.0, model_->prescribed());
        VecCopy(scratch, model_->displacement());
        DMRestoreLocalVector(dm, &scratch);
    }

    /// Writes U into the model (sync_model) and commits the material state of every element at
    /// that displacement.
    void commit_materials(Vec U) {
        sync_model(U);
        for (auto& element : model_->elements()) {
            element.commit(model_->displacement());
        }
    }

    /// Puts every element back to its last committed material state.
    void revert_materials() {
        for (auto& element : model_->elements()) {
            element.revert();
        }
    }


    /// Post-step pipeline, run after every converged step by Monitor and by step().
    ///
    /// It returns at once when step equals the last processed step and t is within 10⁻¹⁴ of its
    /// time, so a step reported twice is processed once. Otherwise it writes U into the model,
    /// commits the material state when the commit rule is on, and, when notifications are on,
    /// calls the on_step of the observer and then the monitor callback.
    ///
    /// \param step  TS step number [-]
    /// \param t     TS time [T]
    /// \param U     global displacement of the TS; borrowed
    /// \param V     global velocity of the TS; borrowed
    void post_step(PetscInt step, double t, Vec U, Vec V) {

        if (step == last_post_step_ && std::abs(t - last_post_time_) < 1e-14) {
            return;
        }

        last_post_step_ = step;
        last_post_time_ = t;

        sync_model(U);

        if (commit_rule_) {
            commit_materials(U);
        }

        if (notify_ && observer_.on_step) {
            solve::StepEvent ev{step, t, U, V};
            observer_.on_step(ev, *model_);
        }

        if (notify_ && monitor_callback_) {
            monitor_callback_(step, t, U, V);
        }
    }


    /// Assembles the initial stiffness K_0 into a matrix that it creates with DMCreateMatrix.
    ///
    /// Model::add_K sums the linear stiffness K_e of every element, built at u = 0 with the
    /// tangent D₀ of the virgin material and no history. K_0 is therefore the stiffness of the
    /// structure before any preload, also when a gravity preload was committed before setup(),
    /// and it holds no geometric stiffness K_σ.
    void assemble_K_0() {
        FALL_N_PETSC_CHECK(DMCreateMatrix(model_->dm(), K0_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(K0_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        FALL_N_PETSC_CHECK(MatZeroEntries(K0_));

        // The elements assemble the stiffness of the virgin material at u = 0,
        // so a preload committed before setup() does not change K₀.
        model_->add_K(K0_);
    }


    /// Builds the influence vector M ĝ_dir of every base excitation.
    ///
    /// ĝ_dir holds 1 at degree of freedom `direction` of every node that has more than
    /// `direction` degrees of freedom and 0 elsewhere. It is written in the local vector and
    /// scattered to the global one (INSERT_VALUES), so constrained degrees of freedom drop out.
    ///
    /// \pre M is assembled (not checked)
    void setup_excitation() {
        DM dm = model_->dm();

        for (auto& gm : ground_motions_) {
            // ĝ_dir: 1 at degree of freedom `direction` of every node that has it
            petsc::OwnedVec g_dir;
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, g_dir.ptr()));
            FALL_N_PETSC_CHECK(VecSet(g_dir, 0.0));

            // ĝ_dir in local space
            Vec g_local;
            DMGetLocalVector(dm, &g_local);
            FALL_N_PETSC_CHECK(VecSet(g_local, 0.0));

            for (const auto& node : model_->domain().nodes()) {
                if (node.num_dofs() > gm.direction) {
                    PetscInt dof_idx = node.dofs()[gm.direction];
                    PetscScalar one = 1.0;
                    FALL_N_PETSC_CHECK(VecSetValueLocal(g_local, dof_idx, one, INSERT_VALUES));
                }
            }
            FALL_N_PETSC_CHECK(VecAssemblyBegin(g_local));
            FALL_N_PETSC_CHECK(VecAssemblyEnd(g_local));

            FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, g_local, INSERT_VALUES, g_dir));
            DMRestoreLocalVector(dm, &g_local);

            // influence = M ĝ_dir
            gm.influence.reset();
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, gm.influence.ptr()));
            FALL_N_PETSC_CHECK(MatMult(M_, g_dir, gm.influence));
        }
    }


public:

    /// The model, as a pointer; not owned.
    auto model() const { return model_; }

    /// The PETSc TS, owned by the analysis, for settings this class does not expose
    /// (TSAlpha2SetRadius, TSSetErrorIfStepFails, ...).
    TS ts() const { return ts_; }

    /// Declares the nonlinear solve profiles of the SNES inside TS.
    ///
    /// One declared profile is active at a time (select_profile); the representation is the
    /// one NonlinearAnalysis uses. After setup() the active profile is applied at once.
    ///
    /// \param profiles  the profiles; an empty list restores the defaults
    void set_profiles(
        std::vector<solve::Profile> profiles)
    {
        profiles_ = std::move(profiles);
        if (is_setup_) {
            apply_profile();
        }
    }

    /// Declared profiles, or the default list when none is declared.
    [[nodiscard]] const std::vector<solve::Profile>&
    profiles() const noexcept
    {
        return active_profiles();
    }

    /// Makes the profile at index active; after setup() it is applied at once. An index past
    /// the end selects the last profile.
    void select_profile(std::size_t index)
    {
        profile_index_ = index;
        if (is_setup_) {
            apply_profile();
        }
    }

    /// Index of the active profile, the requested index clamped to the list.
    [[nodiscard]] std::size_t
    profile_index() const noexcept
    {
        const auto& profiles = active_profiles();
        return std::min(profile_index_,
                        profiles.empty() ? std::size_t{0}
                                         : profiles.size() - 1);
    }

    /// The active profile.
    [[nodiscard]] const solve::Profile&
    profile() const noexcept
    {
        return active_profile();
    }

    /// Sets the mass density ρ of every element (Model::set_density).
    ///
    /// \param rho  mass density [M/L³]
    /// \pre called before setup(), which assembles M once (not checked)
    void set_density(double rho) {
        model_->set_density(rho);
    }

    /// Sets the mass density per physical group (Model::set_density).
    ///
    /// \param density_map      physical-group name → ρ [M/L³]
    /// \param default_density  ρ of the elements whose group is not in the map, or that have
    ///                         no group [M/L³]
    /// \pre called before setup() (not checked)
    void set_density(const std::map<std::string, double>& density_map,
                     double default_density = 0.0)
    {
        model_->set_density(density_map, default_density);
    }

    /// Sets Rayleigh damping C = a₀ M + a₁ K_0 with given coefficients (solve::rayleigh).
    ///
    /// \param alpha_M  mass-proportional coefficient a₀ [1/T]
    /// \param beta_K   stiffness-proportional coefficient a₁ [T]
    /// \pre called before setup(), or followed by refresh_mass_terms() (not checked)
    void set_rayleigh_damping(double alpha_M, double beta_K) {
        damping_ = solve::rayleigh(alpha_M, beta_K);
    }

    /// Sets Rayleigh damping C = a₀ M + a₁ K_0 with the ratio ξ at ω₁ and ω₂
    /// (solve::rayleigh_from_single_ratio): a₀ = 2 ξ ω₁ ω₂ / (ω₁ + ω₂), a₁ = 2 ξ / (ω₁ + ω₂).
    ///
    /// \param omega1  first target circular frequency ω₁ [rad/T]
    /// \param omega2  second target circular frequency ω₂ [rad/T]
    /// \param xi      damping ratio ξ at both frequencies, fraction of critical [-]
    /// \pre called before setup(), or followed by refresh_mass_terms() (not checked)
    void set_rayleigh_damping(double omega1, double omega2, double xi) {
        damping_ = solve::rayleigh_from_single_ratio(omega1, omega2, xi);
    }

    /// Sets any damping callable; setup() calls it with M and K_0.
    ///
    /// \param da  the damping; an empty callable means no damping
    /// \pre called before setup(), or followed by refresh_mass_terms() (not checked)
    void set_damping(solve::Damping da) {
        damping_ = std::move(da);
    }

    /// Rebuilds C and the influence vectors M ĝ_dir after the caller has edited M after setup().
    ///
    /// When a damping is set it zeroes C, creating it if needed, and calls the damping with the
    /// current M and K_0; K_0 is assembled only if it does not exist yet. It then rebuilds the
    /// influence vectors of the base excitations. It does not reassemble M: an edit of M goes
    /// through mass_matrix().
    ///
    /// \throws std::runtime_error when called before setup()
    void refresh_mass_terms()
    {
        if (!is_setup_) {
            throw std::runtime_error(
                "refresh_mass_terms() requires setup().");
        }
        if (damping_) {
            if (!K0_) {
                assemble_K_0();
            }
            if (!C_) {
                FALL_N_PETSC_CHECK(DMCreateMatrix(model_->dm(), C_.ptr()));
                FALL_N_PETSC_CHECK(MatSetOption(
                    C_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
            }
            FALL_N_PETSC_CHECK(MatZeroEntries(C_));
            damping_(M_, K0_, C_);
        }
        if (!ground_motions_.empty()) {
            setup_excitation();
        }
    }

    /// Sets the external force evaluator.
    ///
    /// \param fe  callable fe(t, f_ext_global) that writes f_ext(t) [F] into the zeroed global
    ///            vector; empty means f_ext = 0
    void set_force_function(ForceEvaluator fe) {
        force_evaluator_ = std::move(fe);
    }

    /// Sets the prescribed-value evaluator.
    ///
    /// \param pe  callable pe(t) that writes u_D(t) into Model::prescribed(); the residual and
    ///            the Jacobian call it at every evaluation
    void set_prescribed_function(PrescribedEvaluator pe) {
        prescribed_evaluator_ = std::move(pe);
    }

    /// Takes the loads, prescribed values and base excitations of a pattern.
    ///
    /// When the pattern has loads, the force evaluator becomes Pattern::evaluate_forces; when
    /// it has prescribed values, the prescribed evaluator becomes Pattern::evaluate_prescribed.
    /// Both keep a reference to the pattern. The excitations are copied and appended to those
    /// already set. The initial conditions of the pattern are applied by set_initial_conditions.
    ///
    /// \param bcs  the pattern
    /// \pre bcs outlives the analysis (not checked)
    /// \pre called before setup(), which builds the influence vectors of the excitations, or
    ///      followed by refresh_mass_terms() (not checked)
    void set_pattern(const bc::Pattern<dim>& bcs) {
        // Force evaluator: the nodal loads at time t
        if (!bcs.loads().empty()) {
            force_evaluator_ = [this, &bcs](double t, Vec f_ext_global) {
                DM dm = model_->dm();
                Vec f_local;
                DMGetLocalVector(dm, &f_local);
                bcs.evaluate_forces(t, f_local, *model_);
                DMLocalToGlobal(dm, f_local, ADD_VALUES, f_ext_global);
                DMRestoreLocalVector(dm, &f_local);
            };
        }

        // Prescribed-value evaluator
        if (bcs.has_prescribed()) {
            prescribed_evaluator_ = [this, &bcs](double t) {
                bcs.evaluate_prescribed(t, model_->prescribed(), *model_);
            };
        }

        // Base excitations; setup_excitation() builds their influence vectors
        for (const auto& gm : bcs.excitations()) {
            ground_motions_.push_back({gm.axis, gm.acceleration, {}});
        }
    }

    /// Sets a callback called after each converged step with (step, t, u, u̇).
    ///
    /// It runs after the observer, also when an observer is set, and only while notifications
    /// are on.
    void set_monitor(MonitorCallback mc) {
        monitor_callback_ = std::move(mc);
    }

    /// Sets the residual hook, added to the global residual after f_int (penalty coupling of
    /// embedded bars and end caps).
    void set_residual_hook(InternalResidualHook h) {
        residual_hook_ = std::move(h);
    }
    /// Sets the Jacobian hook, added to J after K_T + a M + v C.
    void set_jacobian_hook(InternalJacobianHook h) {
        jacobian_hook_ = std::move(h);
    }

    /// Sets the observer from its three callbacks.
    ///
    /// on_step runs after every converged step, in step(), step_to(), step_n() and solve();
    /// on_start and on_end run only in solve().
    void set_observer(solve::detail::Callbacks<ModelT> obs) {
        observer_ = std::move(obs);
    }

    /// Sets as observer any object with on_start, on_step and on_end, such as an Observers
    /// composite or an ObserverList (solve::detail::make_callbacks).
    ///
    /// \pre obs outlives the analysis or the next set_observer (not checked)
    template <typename Obs>
    void set_observer(Obs& obs) {
        observer_ = solve::detail::make_callbacks<ModelT>(obs);
    }


    /// Prepares the analysis; the stepping and solve members call it, and later calls return
    /// at once.
    ///
    /// It creates u and u̇ at zero unless set_initial_* made them, assembles M
    /// (Model::assemble_mass), assembles K_0 and C when a damping is set, builds the influence
    /// vectors of the base excitations, creates J, registers the TS callbacks with the context
    /// ctx_, hands u and u̇ to TS2SetSolution, reads the PETSc options (TSSetFromOptions) and
    /// applies the active profile.
    ///
    /// \pre the densities are set (not checked; a zero density gives a zero M)
    void setup() {
        if (is_setup_) return;
        timer_.start("setup");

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
        FALL_N_PETSC_CHECK(VecDuplicate(u_, f_ext_.ptr()));

        // ── Mass matrix M ────────────────────────────────────────────
        FALL_N_PETSC_CHECK(DMCreateMatrix(dm, M_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(M_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        model_->assemble_mass(M_);

        // ── Damping matrix C, when a damping is set ─────────────────
        if (damping_) {
            // The damping takes the initial stiffness K_0
            if (!K0_) assemble_K_0();

            FALL_N_PETSC_CHECK(DMCreateMatrix(dm, C_.ptr()));
            FALL_N_PETSC_CHECK(MatSetOption(C_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
            damping_(M_, K0_, C_);
        }

        // ── Influence vectors of the base excitations ───────────────
        if (!ground_motions_.empty()) {
            setup_excitation();
        }

        // ── Jacobian matrix J ────────────────────────────────────────
        FALL_N_PETSC_CHECK(DMCreateMatrix(dm, K_eff_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(K_eff_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));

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


    /// Sets the displacement u from a global vector, creating u if needed.
    ///
    /// Before setup() it is the initial displacement. After setup() it overwrites the live TS
    /// solution, without restarting the integrator.
    ///
    /// \param u0_global  global vector on the DM of the model [L], [rad]; copied, not owned
    void set_initial_displacement(Vec u0_global) {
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
    void set_initial_velocity(Vec v0_global) {
        if (!v_) {
            DM dm = model_->dm();
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(v0_global, v_));
    }

    /// Sets u and u̇ from the initial conditions of a pattern.
    ///
    /// Both vectors are zeroed; Pattern::apply_initial_displacement and apply_initial_velocity
    /// write the listed nodes in local vectors, which are scattered to u and u̇ (INSERT_VALUES),
    /// so values at constrained degrees of freedom drop out.
    ///
    /// \param bcs  the pattern; only read during the call
    void set_initial_conditions(const bc::Pattern<dim>& bcs) {
        DM dm = model_->dm();

        if (!u_) FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, u_.ptr()));
        if (!v_) FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v_.ptr()));
        FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
        FALL_N_PETSC_CHECK(VecSet(v_, 0.0));

        // Write the initial conditions in local space, then scatter to global
        Vec u_local, v_local;
        DMGetLocalVector(dm, &u_local);
        DMGetLocalVector(dm, &v_local);
        VecSet(u_local, 0.0);
        VecSet(v_local, 0.0);

        bcs.apply_initial_displacement(u_local, *model_);
        bcs.apply_initial_velocity(v_local, *model_);

        DMLocalToGlobal(dm, u_local, INSERT_VALUES, u_);
        DMLocalToGlobal(dm, v_local, INSERT_VALUES, v_);

        DMRestoreLocalVector(dm, &u_local);
        DMRestoreLocalVector(dm, &v_local);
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
    bool step() {
        setup();

        // TSStep needs a step budget and does not advance a TS whose reason is already
        // converged (from an earlier step): reset the reason, allow one more step and keep
        // the maximum time out of the way.
        FALL_N_PETSC_CHECK(TSSetConvergedReason(ts_, TS_CONVERGED_ITERATING));
        FALL_N_PETSC_CHECK(TSSetMaxSteps(ts_, num_steps() + 1));
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, time() + 100.0 * time_step()));
        FALL_N_PETSC_CHECK(TSStep(ts_));

        PetscInt  sn;
        PetscReal t;
        Vec U_cur, V_cur;
        FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &sn));
        FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
        FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));
        post_step(sn, static_cast<double>(t), U_cur, V_cur);

        TSConvergedReason reason;
        FALL_N_PETSC_CHECK(TSGetConvergedReason(ts_, &reason));

        // TS_CONVERGED_ITS (maximum steps reached) is expected, since the
        // budget was one step; only a negative reason is a divergence.
        return (reason >= 0);
    }

    /// Advances until time() ≥ t_target with the director of set_director, if any.
    ///
    /// \return proceed when t_target is reached, pause or stop when the director returned it,
    ///         stop when a step failed. After pause, step_to resumes.
    solve::StepVerdict step_to(double t_target) {
        return step_to(t_target, director_);
    }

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
    solve::StepVerdict step_to(double t_target,
                                const solve::StepDirector<ModelT>& director)
    {
        setup();

        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, t_target));
        FALL_N_PETSC_CHECK(TSSetExactFinalTime(ts_, TS_EXACTFINALTIME_MATCHSTEP));

        while (time() < t_target - 1e-14) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }

            PetscInt  sn;
            PetscReal t;
            Vec U_cur, V_cur;
            FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &sn));
            FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
            FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));

            // The director sees the converged step
            if (director) {
                solve::StepEvent ev{sn, static_cast<double>(t), U_cur, V_cur};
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
    solve::StepVerdict step_n(int n) {
        return step_n(n, director_);
    }

    /// Advances n time steps, evaluating director after every step.
    ///
    /// \param n         number of steps [-]
    /// \param director  director evaluated after every converged step; empty means none
    /// \return proceed after n steps, the verdict of the director when it is not proceed,
    ///         stop when a step failed
    solve::StepVerdict step_n(int n,
                               const solve::StepDirector<ModelT>& director)
    {
        setup();

        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }

            PetscInt  sn;
            PetscReal t;
            Vec U_cur, V_cur;
            FALL_N_PETSC_CHECK(TSGetStepNumber(ts_, &sn));
            FALL_N_PETSC_CHECK(TSGetTime(ts_, &t));
            FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));

            if (director) {
                solve::StepEvent ev{sn, static_cast<double>(t), U_cur, V_cur};
                auto verdict = director(ev, *model_);
                if (verdict != solve::StepVerdict::proceed) {
                    return verdict;
                }
            }
        }
        return solve::StepVerdict::proceed;
    }


    /// Sets the time step Δt of the TS [T].
    void set_time_step(double dt) {
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt));
    }

    /// Time step Δt of the TS [T].
    double time_step() const {
        PetscReal dt;
        TSGetTimeStep(ts_, &dt);
        return dt;
    }

    /// Sets the TS type, such as TSALPHA2. Only second-order types work, because the analysis
    /// registers only I2Function and I2Jacobian; PETSc sets the type up at the next step.
    void set_integrator(TSType type) {
        FALL_N_PETSC_CHECK(TSSetType(ts_, type));
    }

    /// Sets the director that step_to(t) and step_n(n) use.
    void set_director(solve::StepDirector<ModelT> dir) {
        director_ = std::move(dir);
    }

    /// Chooses whether the post-step pipeline commits the material state (true, the default).
    /// With false the caller commits through commit().
    void set_commit_rule(bool enabled) { commit_rule_ = enabled; }
    /// True when the post-step pipeline commits the material state.
    [[nodiscard]] bool commit_rule() const noexcept { return commit_rule_; }

    /// Chooses whether the post-step pipeline calls the observer's on_step and the monitor
    /// callback (true, the default); on_start and on_end of solve() are not affected.
    void set_observer_notifications(bool enabled) {
        notify_ = enabled;
    }

    /// Commits the current TS solution: writes it into the model, commits the material state of
    /// every element and recomputes the material-point strains (Model::update_strains).
    void commit() {
        Vec U_cur, V_cur;
        FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));
        sync_model(U_cur);
        commit_materials(U_cur);
        model_->update_strains();
    }

    /// Copy of the state: u, u̇, the model with its material state, time, step number and Δt.
    ///
    /// \return the checkpoint, which owns its copies; a vector not created yet stays empty
    [[nodiscard]] checkpoint_type checkpoint() const {
        checkpoint_type checkpoint;

        if (u_) {
            FALL_N_PETSC_CHECK(VecDuplicate(u_.get(),
                                            checkpoint.displacement.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(u_.get(),
                                       checkpoint.displacement.get()));
        }

        if (v_) {
            FALL_N_PETSC_CHECK(VecDuplicate(v_.get(),
                                            checkpoint.velocity.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(v_.get(),
                                       checkpoint.velocity.get()));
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
    void restore(const checkpoint_type& checkpoint) {
        setup();
        revert_materials();
        model_->restore(checkpoint.model);

        if (checkpoint.displacement && u_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.displacement.get(), u_.get()));
        }

        if (checkpoint.velocity && v_) {
            FALL_N_PETSC_CHECK(VecCopy(checkpoint.velocity.get(), v_.get()));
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


    /// Integrates from the current TS time (0 before the first step) to t_final with step dt.
    ///
    /// It logs the interval (util::Level::info), calls the observer's on_start, runs TSSolve
    /// (the TS monitor runs the post-step pipeline), logs the outcome (info, or warning when the
    /// TS diverged), writes the final u + u_D into the model and calls on_end. The time step is matched at t_final (TS_EXACTFINALTIME_MATCHSTEP).
    ///
    /// \param t_final  final time [T]
    /// \param dt       time step Δt [T]
    /// \return true when the converged reason of the TS is not negative
    /// \throws petsc::Error when a step fails and the TS stops on failed steps (the PETSc
    ///         default); on_end is not called then
    bool solve(double t_final, double dt) {
        setup();

        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt));
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, t_final));
        FALL_N_PETSC_CHECK(TSSetExactFinalTime(ts_, TS_EXACTFINALTIME_MATCHSTEP));

        util::info("DynamicAnalysis", "solving from t=0 to t={:.6f}, dt={:.6e}", t_final, dt);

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

        const auto outcome = (reason >= 0) ? util::Level::info : util::Level::warning;
        if (util::enabled(outcome)) {
            util::log(outcome, "DynamicAnalysis",
                      std::format("{} at t={:.6f} after {} steps (reason={})",
                                  (reason >= 0) ? "COMPLETED" : "DIVERGED",
                                  static_cast<double>(final_time), static_cast<int>(steps),
                                  static_cast<int>(reason)));
        }

        // Write the final state into the model
        timer_.start("post");
        {
            DM dm = model_->dm();
            VecSet(model_->displacement(), 0.0);
            FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, u_, INSERT_VALUES, model_->displacement()));
            FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, u_, INSERT_VALUES, model_->displacement()));
            VecAXPY(model_->displacement(), 1.0, model_->prescribed());
        }
        timer_.stop("post");

        // ── Observer: on_end ─────────────────────────────────────────
        if (observer_.on_end)
            observer_.on_end(*model_);

        return (reason >= 0);
    }

    /// Integrates from t_start to t_final with step dt, without log messages or timing.
    ///
    /// Same sequence as solve(t_final, dt) after setting the TS time to t_start, including the
    /// final update of the model that adds the prescribed values of Model::prescribed().
    ///
    /// \param t_start  initial time [T]
    /// \param t_final  final time [T]
    /// \param dt       time step Δt [T]
    /// \return true when the converged reason of the TS is not negative
    bool solve(double t_start, double t_final, double dt) {
        setup();

        FALL_N_PETSC_CHECK(TSSetTime(ts_, t_start));
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt));
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, t_final));
        FALL_N_PETSC_CHECK(TSSetExactFinalTime(ts_, TS_EXACTFINALTIME_MATCHSTEP));

        // ── Observer: on_start ───────────────────────────────────────
        if (observer_.on_start)
            observer_.on_start(*model_);

        FALL_N_PETSC_CHECK(TSSolve(ts_, u_));

        TSConvergedReason reason;
        FALL_N_PETSC_CHECK(TSGetConvergedReason(ts_, &reason));

        // Write the final state into the model
        {
            DM dm = model_->dm();
            VecSet(model_->displacement(), 0.0);
            FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, u_, INSERT_VALUES, model_->displacement()));
            FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, u_, INSERT_VALUES, model_->displacement()));
            VecAXPY(model_->displacement(), 1.0, model_->prescribed());
        }

        // ── Observer: on_end ─────────────────────────────────────────
        if (observer_.on_end)
            observer_.on_end(*model_);

        return (reason >= 0);
    }


    /// Global displacement u, the TS solution; borrowed, null before setup().
    Vec solution()  const { return u_; }
    /// Global velocity u̇; borrowed, null before setup().
    Vec velocity()      const { return v_; }
    /// Mass matrix M; borrowed, null before setup().
    Mat mass_matrix()   const { return M_; }
    /// Damping matrix C; borrowed, null without damping or before setup().
    Mat damping_matrix() const { return C_; }

    /// Kinetic energy ½ u̇ᵀ M u̇ of the current velocity [F·L]; 0 when u̇ or M does not exist.
    ///
    /// It is the convergence indicator of dynamic relaxation, where a held prescription is
    /// relaxed to static equilibrium.
    [[nodiscard]] double kinetic_energy() const {
        if (!v_ || !M_) return 0.0;
        Vec tmp = nullptr;
        FALL_N_PETSC_CHECK(VecDuplicate(v_.get(), &tmp));
        FALL_N_PETSC_CHECK(MatMult(M_, v_.get(), tmp));
        PetscScalar ke = 0.0;
        FALL_N_PETSC_CHECK(VecDot(v_.get(), tmp, &ke));
        FALL_N_PETSC_CHECK(VecDestroy(&tmp));
        return 0.5 * PetscRealPart(ke);
    }

    /// Euclidean norm ‖u̇‖₂ of the current global velocity; 0 when it does not exist.
    [[nodiscard]] double velocity_norm() const {
        if (!v_) return 0.0;
        PetscReal n = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(v_.get(), NORM_2, &n));
        return static_cast<double>(n);
    }

    /// Sets the velocity to zero, keeps the current displacement and restarts the integrator,
    /// so the next step starts from rest.
    ///
    /// It is the kinetic-damping move of dynamic relaxation: it removes the accumulated
    /// momentum that would otherwise overshoot the static equilibrium at load reversals.
    void reset_velocity() {
        setup();
        Vec U_cur = nullptr, V_cur = nullptr;
        FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));
        if (U_cur != u_.get())
            FALL_N_PETSC_CHECK(VecCopy(U_cur, u_.get()));
        FALL_N_PETSC_CHECK(VecZeroEntries(v_.get()));
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_.get(), v_.get()));
        FALL_N_PETSC_CHECK(TSRestartStep(ts_));
    }

    /// Overwrites u with U_ext, sets the velocity to zero and restarts the integrator.
    ///
    /// A dynamic-relaxation driver uses it to start each increment from a predictor
    /// extrapolated along the degree-of-freedom trajectory, so that the relaxation stays on the
    /// continuous branch and does not settle on another equilibrium at load reversals.
    ///
    /// \param U_ext  global displacement on the DM of the model [L], [rad]; copied, not owned
    void set_displacement(Vec U_ext) {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(U_ext, u_.get()));
        FALL_N_PETSC_CHECK(VecZeroEntries(v_.get()));
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_.get(), v_.get()));
        FALL_N_PETSC_CHECK(TSRestartStep(ts_));
    }

    /// Timers of the sections setup, solve and post, read only.
    const util::Timer& timer() const { return timer_; }
    /// Timers of the sections setup, solve and post.
          util::Timer& timer()       { return timer_; }

    /// Current TS time [T].
    double time() const {
        PetscReal t;
        TSGetTime(ts_, &t);
        return t;
    }

    /// Current TS step number [-].
    PetscInt num_steps() const {
        PetscInt s;
        TSGetStepNumber(ts_, &s);
        return s;
    }

    /// Values of all degrees of freedom of one node in the current u, prescribed values
    /// included.
    ///
    /// \param node_id  id of the node, the key of Domain::node(id)
    /// \return one value per degree of freedom of the node, in node order [L], [rad]
    std::vector<double> nodal_displacement(std::size_t node_id) const {
        DM dm = model_->dm();
        Vec u_local;
        DMGetLocalVector(dm, &u_local);
        VecSet(u_local, 0.0);
        FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, u_, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, u_, INSERT_VALUES, u_local));
        VecAXPY(u_local, 1.0, model_->prescribed());

        const auto& node = model_->domain().node(node_id);
        auto num_dofs = node.num_dofs();
        std::vector<double> u(num_dofs);
        std::vector<PetscInt> idx(node.dofs().begin(), node.dofs().end());
        VecGetValues(u_local, static_cast<PetscInt>(num_dofs), idx.data(), u.data());

        DMRestoreLocalVector(dm, &u_local);
        return u;
    }

    /// State handed to the next analysis phase: u, u̇, time and step number.
    ///
    /// \return a Handoff whose vectors are borrowed from this analysis and valid while it lives
    solve::Handoff handoff() const {
        return solve::Handoff{
            .displacement = u_,
            .velocity     = v_,
            .time         = time(),
            .step         = num_steps()
        };
    }


    /// Makes the TS on PETSC_COMM_WORLD with the DM of the model and the type TSALPHA2.
    ///
    /// \param model  the model; not owned, it must outlive the analysis
    explicit DynamicAnalysis(ModelT* model) : model_{model} {
        FALL_N_PETSC_CHECK(TSCreate(PETSC_COMM_WORLD, ts_.ptr()));
        FALL_N_PETSC_CHECK(TSSetDM(ts_, model_->dm()));

        // Default: generalized-α
        FALL_N_PETSC_CHECK(TSSetType(ts_, TSALPHA2));
    }

    /// Makes an analysis without model and without TS; no member may be called on it, and
    /// since the class can be neither copied nor moved into, it cannot receive a model later.
    DynamicAnalysis() = default;

    /// Destroys the owned TS, matrices and vectors.
    ~DynamicAnalysis() = default;

    // Neither copyable nor movable. setup() registers &ctx_ (which holds
    // `this`) as the context of the TS I2Function, I2Jacobian and monitor,
    // and set_pattern() stores lambdas that capture `this`. Build the
    // analysis in place from the model.
    DynamicAnalysis(const DynamicAnalysis&)            = delete;
    DynamicAnalysis& operator=(const DynamicAnalysis&) = delete;
    DynamicAnalysis(DynamicAnalysis&&)                 = delete;
    DynamicAnalysis& operator=(DynamicAnalysis&&)      = delete;
};


} // namespace fall_n
