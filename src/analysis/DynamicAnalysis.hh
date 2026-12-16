#ifndef FALL_N_SRC_ANALYSIS_DYNAMIC_ANALYSIS_HH
#define FALL_N_SRC_ANALYSIS_DYNAMIC_ANALYSIS_HH

// =============================================================================
//  DynamicAnalysis — PETSc TS-driven structural dynamic solver
// =============================================================================
//
//  Solves the second-order structural dynamics equation:
//
//      M·ü + C·u̇ + f_int(u) = f_ext(t)
//
//  using PETSc's TS (Time Stepping) framework with the I2Function interface
//  for second-order implicit systems:
//
//      F(t, u, u̇, ü) = M·ü + C·u̇ + f_int(u) − f_ext(t) = 0
//
//  Jacobian:
//
//      J = ∂F/∂u + v·∂F/∂u̇ + a·∂F/∂ü = K_T(u) + v·C + a·M
//
//  where v and a are shift parameters provided by PETSc.
//
//  ─── Supported time-stepping algorithms ─────────────────────────────────
//
//  PETSc TS provides a rich set of methods via command-line or API:
//
//    IMPLICIT (recommended for structural dynamics):
//      -ts_type alpha2   : Generalized-α (Chung-Hulbert, 1993)
//                          Second-order accurate, A-stable, controllable
//                          high-frequency dissipation via ρ∞ ∈ [0,1].
//                          Use TSAlpha2SetRadius(ts, rho_inf) to control.
//
//      With ρ∞ = 1 (the default) TSALPHA2 has α_m = α_f = γ = 1/2, β = 1/4: the
//      trapezoidal rule (average-acceleration Newmark), second order, no dissipation.
//      PETSc has no separate Newmark TS type.
//
//    Only second-order TS types work: the analysis registers I2Function and
//    I2Jacobian (M ü + C u̇ + f_int(u) = f_ext) and no RHS or first-order
//    IFunction, so explicit types such as euler or rk stop with a PETSc error.
//
//    The default is alpha2 (generalized-α) with ρ∞ = 1.0 (no dissipation).
//
//  ─── Material & geometric nonlinearity ──────────────────────────────────
//
//  Both are supported transparently:
//
//    Material NL:  ContinuumElement calls material.compute_response(ε) and
//                  material.tangent(ε) through the Strategy pattern.
//                  Inelastic materials with MemoryState are automatically
//                  committed after each converged time step.
//
//    Geometric NL: Controlled by the KinematicPolicy template parameter:
//                  SmallStrain      → linear kinematics, no K_σ
//                  TotalLagrangian  → Green-Lagrange E, 2nd Piola S, + K_σ
//                  UpdatedLagrangian → co-rotational update
//
//  ─── Parallel assembly ──────────────────────────────────────────────────
//
//  Internal force and tangent stiffness use the same 3-phase parallel
//  pattern as NonlinearAnalysis:
//    1. Extract element DOFs (sequential PETSc read)
//    2. Compute element contributions (OpenMP parallel)
//    3. Inject into PETSc vectors/matrices (sequential)
//
//  ─── Ground motion input ────────────────────────────────────────────────
//
//  For earthquake analysis, provide a GroundMotionBC.  The pseudo-force
//  −M·ĝ_dir·a_g(t) is computed during each I2Function evaluation using
//  the global influence vector and mass matrix.
//
//  ─── VTK time series output ─────────────────────────────────────────────
//
//  Register a snapshot callback to write VTK files at regular intervals.
//  The callback receives (step, time, displacement, velocity) and can
//  use VTKModelExporter to write .vtu snapshots.
//
// =============================================================================

#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

#include <petscts.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include "../petsc/PetscRaii.hh"
#include <fall_n/petsc/check.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/util/parallel_for.hh>
#include "AnalysisRouteAudit.hh"
#include "Damping.hh"
#include "AnalysisObserver.hh"
#include "NonlinearSolvePolicy.hh"
#include "StepDirector.hh"
#include "SteppableSolver.hh"


namespace fall_n {

template <typename MaterialPolicy,
          typename KinematicPolicy = kin::SmallStrain,
          std::size_t ndofs = MaterialPolicy::dim,
          typename ElemPolicy = SingleElementPolicy<elem::Continuum<MaterialPolicy, ndofs, KinematicPolicy>>>
class DynamicAnalysis {
public:
    using analysis_route_tag =
        solve::AnalysisRouteTag<solve::AnalysisRouteKind::implicit_second_order_dynamics>;
    static constexpr solve::AnalysisRouteKind analysis_route_kind =
        solve::AnalysisRouteKind::implicit_second_order_dynamics;
    static constexpr solve::AnalysisRouteAuditScope analysis_route_audit_scope =
        solve::canonical_analysis_route_audit_scope(analysis_route_kind);

private:
    using ModelT = Model<MaterialPolicy, KinematicPolicy, ndofs, ElemPolicy>;
    static constexpr auto dim = MaterialPolicy::dim;

public:
    using model_type = ModelT;
    using element_type = typename ModelT::element_type;

private:

    ModelT* model_{nullptr};
    petsc::OwnedTS ts_{};

    // ── System matrices ────────────────────────────────────────────────
    petsc::OwnedMat M_{};    // Mass matrix (assembled once at setup, constant)
    petsc::OwnedMat C_{};    // Damping matrix (optional, assembled at setup)
    petsc::OwnedMat K_eff_{};    // Jacobian work matrix: a·M + v·C + K_t(u)
    petsc::OwnedMat K0_{};   // Initial stiffness (for Rayleigh damping)

    // ── System vectors ─────────────────────────────────────────────────
    petsc::OwnedVec u_{};       // Global displacement
    petsc::OwnedVec v_{};       // Global velocity
    petsc::OwnedVec r_{};  // Work vector for residual assembly
    petsc::OwnedVec f_ext_{}; // Pre-allocated work vector for f_ext

    bool is_setup_{false};

    // ─── Performance timing ───────────────────────────────────────
    util::Timer timer_;

    // ── Configuration ────────────────────────────────────────────────

    // External force evaluator: fills a GLOBAL Vec with f_ext(t)
    using ForceEvaluator = std::function<void(double t, Vec f_ext_global)>;
    ForceEvaluator force_evaluator_;

    // Prescribed displacement evaluator: fills the model's imposed_solution
    using PrescribedEvaluator = std::function<void(double t)>;
    PrescribedEvaluator prescribed_evaluator_;

    // Damping assembler
    solve::Damping damping_;

    // Post-step monitor callback (legacy interface)
    using MonitorCallback = std::function<void(PetscInt step, double t, Vec u, Vec v)>;
    MonitorCallback monitor_callback_;

    // Displacement-dependent hooks for the penalty coupling of embedded bars to the
    // host and of end caps (the quasi-static analysis adds them through
    // NLAnalysis::set_*_hook). Without them an embedded bar is uncoupled in dynamics.
    using InternalResidualHook =
        std::function<void(Vec u_local, Vec residual_global, DM dm)>;
    using InternalJacobianHook =
        std::function<void(Vec u_local, Mat jacobian, DM dm)>;
    InternalResidualHook residual_hook_;
    InternalJacobianHook jacobian_hook_;

    // Observer pipeline (new interface — replaces monitor_callback_ when set)
    solve::detail::Callbacks<ModelT> observer_;

    // Step director for condition-based breakpoints (optional)
    solve::StepDirector<ModelT> director_;

    // Deduplicate post-step processing when PETSc monitor and manual stepping
    // both report the same converged step.
    PetscInt last_post_step_{-1};
    double   last_post_time_{-std::numeric_limits<double>::infinity()};
    bool     commit_rule_{true};
    bool     notify_{true};
    std::vector<solve::Profile> profiles_{};
    std::size_t profile_index_{0};

    // Ground motion influence vectors (one per direction with ground motion)
    struct GroundMotion {
        std::size_t direction;
        bc::TimeFunction acceleration;
        petsc::OwnedVec influence;   // M·ĝ_dir (precomputed)
    };
    std::vector<GroundMotion> ground_motions_;

public:
    struct Checkpoint {
        typename ModelT::checkpoint_type model{};
        petsc::OwnedVec displacement{};
        petsc::OwnedVec velocity{};
        double   time{0.0};
        PetscInt step{0};
        double   time_step{0.0};
    };

    using checkpoint_type = Checkpoint;

private:


    // ── TS callback context ──────────────────────────────────────────

    struct Context {
        DynamicAnalysis* self;
        ModelT*          model;

        // Reusable scratch buffers for I2Function / I2Jacobian element
        // assembly. Resized lazily; capacity preserved across TS steps to
        // avoid heap thrash inside the time-integration hot path.
        std::vector<Eigen::VectorXd> u_e{};
        std::vector<Eigen::VectorXd> f_e{};
        std::vector<Eigen::MatrixXd> K_e{};
    };
    Context ctx_{};

    [[nodiscard]] const std::vector<solve::Profile>&
    active_profiles() const noexcept
    {
        return solve::detail::active_profiles(profiles_);
    }

    [[nodiscard]] const solve::Profile&
    active_profile() const noexcept
    {
        return solve::detail::select_profile(
            profiles_,
            profile_index_);
    }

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


    // =================================================================
    //  I2Function:  F(t, u, u̇, ü) = M·ü + C·u̇ + f_int(u) − f_ext(t)
    // =================================================================
    //
    //  A trial state outside a material's domain (fall_n::DomainError) is
    //  reported as a domain error to the SNES that TS uses for the stage.

    // SNES of the implicit stage, or nullptr when TS has none.
    [[nodiscard]] static SNES stage_snes_(TS ts) noexcept
    {
        SNES snes = nullptr;
        if (ts == nullptr || TSGetSNES(ts, &snes) != PETSC_SUCCESS) {
            return nullptr;
        }
        return snes;
    }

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

    static void assemble_residual_(Context* ctx, PetscReal t,
                                   Vec U, Vec Udot, Vec Uddot, Vec F)
    {
        auto* self  = ctx->self;
        auto* model = ctx->model;
        DM    dm    = model->dm();

        // ── 1. Compute f_int(u) ─────────────────────────────────────
        //  The local vectors go back to the DM also when a material update
        //  throws.

        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, U, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, U, INSERT_VALUES, u_local));

        // Add prescribed displacements if applicable
        if (self->prescribed_evaluator_) {
            self->prescribed_evaluator_(t);
        }
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model->prescribed()));

        const auto num_elems = model->elements().size();

        // Reuse persistent scratch buffers (capacity preserved across calls)
        auto& elem_dofs = ctx->u_e;
        auto& elem_f    = ctx->f_e;
        elem_dofs.resize(num_elems);
        elem_f   .resize(num_elems);

        // Phase 1: Extract element DOFs (sequential)
        for (std::size_t e = 0; e < num_elems; ++e) {
            elem_dofs[e] = model->elements()[e].gather(u_local);
        }

        // Phase 2: Compute element internal forces (parallel)
        util::parallel_for(num_elems, [&](std::size_t e) {
            elem_f[e] = model->elements()[e].internal_force(elem_dofs[e]);
        });

        // Phase 3: Inject into local vector (sequential)
        petsc::DMLocalVector f_int_local_lease{dm};
        Vec f_int_local = f_int_local_lease;
        FALL_N_PETSC_CHECK(VecSet(f_int_local, 0.0));

        for (std::size_t e = 0; e < num_elems; ++e) {
            const auto& dofs = model->elements()[e].dofs();
            FALL_N_PETSC_CHECK(VecSetValues(f_int_local, static_cast<PetscInt>(dofs.size()),
                         dofs.data(), elem_f[e].data(), ADD_VALUES));
        }

        // Scatter f_int to global → F = f_int
        FALL_N_PETSC_CHECK(VecSet(F, 0.0));
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, f_int_local, ADD_VALUES, F));

        // ── 1b. F += penalty coupling forces (bar to host, end caps) ──
        //  Required: without them an embedded bar is uncoupled.
        if (self->residual_hook_) {
            self->residual_hook_(u_local, F, dm);
            FALL_N_PETSC_CHECK(VecAssemblyBegin(F));
            FALL_N_PETSC_CHECK(VecAssemblyEnd(F));
        }

        // ── 2. F += M·ü ─────────────────────────────────────────────
        FALL_N_PETSC_CHECK(MatMultAdd(self->M_, Uddot, F, F));

        // ── 3. F += C·u̇  (if damping exists) ────────────────────────
        if (self->C_) {
            FALL_N_PETSC_CHECK(MatMultAdd(self->C_, Udot, F, F));
        }

        // ── 4. F −= f_ext(t) ────────────────────────────────────────
        //  Uses pre-allocated work vector to avoid per-step allocation.
        if (self->force_evaluator_) {
            FALL_N_PETSC_CHECK(VecSet(self->f_ext_, 0.0));
            self->force_evaluator_(t, self->f_ext_);
            FALL_N_PETSC_CHECK(VecAXPY(F, -1.0, self->f_ext_));
        }

        // ── 5. F −= ground motion pseudo-forces: −M·ĝ·a_g(t) ───────
        for (const auto& gm : self->ground_motions_) {
            double ag = gm.acceleration(t);
            // f_pseudo = M · influence_vector (precomputed)
            // F += ag * M·ĝ  (note: influence = M·ĝ already)
            FALL_N_PETSC_CHECK(VecAXPY(F, ag, gm.influence));
        }
    }


    // =================================================================
    //  I2Jacobian:  J = K_T(u) + v·C + a·M
    // =================================================================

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

    static void assemble_jacobian_(Context* ctx, PetscReal t, Vec U,
                                   PetscReal v, PetscReal a, Mat J_mat)
    {
        auto* self  = ctx->self;
        auto* model = ctx->model;
        DM    dm    = model->dm();

        // ── 1. Assemble tangent stiffness K_t(u) ────────────────────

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

        // Reuse persistent scratch buffers (capacity preserved across calls)
        auto& elem_dofs = ctx->u_e;
        auto& elem_K    = ctx->K_e;
        elem_dofs.resize(num_elems);
        elem_K   .resize(num_elems);

        // Phase 1: Extract element DOFs (sequential)
        for (std::size_t e = 0; e < num_elems; ++e) {
            elem_dofs[e] = model->elements()[e].gather(u_local);
        }

        // Phase 2: Compute element tangent stiffness (parallel)
        util::parallel_for(num_elems, [&](std::size_t e) {
            elem_K[e] = model->elements()[e].K_T(elem_dofs[e]);
        });

        // Phase 3: Inject into PETSc Mat (sequential)
        for (std::size_t e = 0; e < num_elems; ++e) {
            const auto& dofs = model->elements()[e].dofs();
            FALL_N_PETSC_CHECK(petsc::add_matrix(J_mat, dofs, elem_K[e]));
        }

        FALL_N_PETSC_CHECK(MatAssemblyBegin(J_mat, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(J_mat, MAT_FINAL_ASSEMBLY));

        // ── 2. J += a·M and J += v·C (base pattern, before the coupling) ──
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


    // =================================================================
    //  Post-step monitor — commit material state + user callback
    // =================================================================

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

    void commit_materials(Vec U) {
        sync_model(U);
        for (auto& element : model_->elements()) {
            element.commit(model_->displacement());
        }
    }

    void revert_materials() {
        for (auto& element : model_->elements()) {
            element.revert();
        }
    }


    // =================================================================
    //  post_step_ — extracted core of the post-step pipeline
    // =================================================================
    //
    //  Called after every converged time step (from Monitor or from
    //  the manual step() API).  Performs:
    //    1. Material state commit
    //    2. Model state vector update
    //    3. Observer notification
    //    4. Legacy monitor callback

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


    // =================================================================
    //  Assemble initial stiffness (for Rayleigh damping)
    // =================================================================

    void assemble_K_0() {
        FALL_N_PETSC_CHECK(DMCreateMatrix(model_->dm(), K0_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(K0_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        FALL_N_PETSC_CHECK(MatZeroEntries(K0_));

        // The elements assemble the stiffness of the virgin material at u = 0,
        // so a preload committed before setup() does not change K₀.
        model_->add_K(K0_);
    }


    // =================================================================
    //  Setup ground motion influence vectors
    // =================================================================

    void setup_excitation() {
        DM dm = model_->dm();

        for (auto& gm : ground_motions_) {
            // Create unit direction vector:  ĝ[i] = 1 if dof % dim == direction
            petsc::OwnedVec g_dir;
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, g_dir.ptr()));
            FALL_N_PETSC_CHECK(VecSet(g_dir, 0.0));

            // Build ĝ in local space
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

            // influence = M · ĝ
            gm.influence.reset();
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, gm.influence.ptr()));
            FALL_N_PETSC_CHECK(MatMult(M_, g_dir, gm.influence));
        }
    }


public:

    // =================================================================
    //  Configuration API
    // =================================================================

    /// Get the underlying model.
    auto model() const { return model_; }

    /// Get the PETSc TS handle (for advanced configuration).
    TS ts() const { return ts_; }

    /// Declare the nonlinear solve profiles used by the SNES embedded in TS.
    ///
    /// The dynamic route currently activates one declared profile at a time,
    /// which keeps the extension point explicit without yet coupling stepwise
    /// retry logic to PETSc TS internals.  The shared profile representation
    /// is the same one used by NonlinearAnalysis, so future quasi-Newton,
    /// trust-region, or least-squares-style strategies can be introduced in a
    /// consistent way across quasi-static and dynamic paths.
    void set_profiles(
        std::vector<solve::Profile> profiles)
    {
        profiles_ = std::move(profiles);
        if (is_setup_) {
            apply_profile();
        }
    }

    [[nodiscard]] const std::vector<solve::Profile>&
    profiles() const noexcept
    {
        return active_profiles();
    }

    void select_profile(std::size_t index)
    {
        profile_index_ = index;
        if (is_setup_) {
            apply_profile();
        }
    }

    [[nodiscard]] std::size_t
    profile_index() const noexcept
    {
        const auto& profiles = active_profiles();
        return std::min(profile_index_,
                        profiles.empty() ? std::size_t{0}
                                         : profiles.size() - 1);
    }

    [[nodiscard]] const solve::Profile&
    profile() const noexcept
    {
        return active_profile();
    }

    /// Set density uniformly on all elements.
    void set_density(double rho) {
        model_->set_density(rho);
    }

    /// Set density per physical group.
    void set_density(const std::map<std::string, double>& density_map,
                     double default_density = 0.0)
    {
        model_->set_density(density_map, default_density);
    }

    /// Set Rayleigh damping:  C = α·M + β·K₀
    void set_rayleigh_damping(double alpha_M, double beta_K) {
        damping_ = solve::rayleigh(alpha_M, beta_K);
    }

    /// Set damping from two frequencies and a single ratio.
    void set_rayleigh_damping(double omega1, double omega2, double xi) {
        damping_ = solve::rayleigh_from_single_ratio(omega1, omega2, xi);
    }

    /// Set custom damping assembler.
    void set_damping(solve::Damping da) {
        damping_ = std::move(da);
    }

    /// Rebuild damping and ground-motion pseudo-force carriers after a
    /// deliberate mass-matrix edit.
    ///
    /// Changing M after setup invalidates both Rayleigh damping C(M,K0) and
    /// the cached seismic influence vectors M*g_dir.  Keeping this refresh
    /// explicit makes benchmark-level mass-policy audits reproducible without
    /// weakening the default setup path.
    void refresh_mass_terms()
    {
        if (!is_setup_) {
            throw std::runtime_error(
                "refresh_inertial_operators_after_mass_edit() requires setup().");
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

    /// Set external force evaluator.
    ///
    /// The function receives (t, f_ext_global) and must fill f_ext_global
    /// with the external force vector at time t.
    void set_force_function(ForceEvaluator fe) {
        force_evaluator_ = std::move(fe);
    }

    /// Set prescribed displacement evaluator.
    ///
    /// The function receives (t) and must update the model's
    /// imposed_solution vector with u_D(t).
    void set_prescribed_function(PrescribedEvaluator pe) {
        prescribed_evaluator_ = std::move(pe);
    }

    /// Set external forces from a BoundaryConditionSet.
    ///
    /// Convenience method that creates force and prescribed evaluators
    /// from the BC set.
    void set_pattern(const bc::Pattern<dim>& bcs) {
        // Force evaluator: evaluate all NodalForceBCs at time t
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

        // Prescribed displacement evaluator
        if (bcs.has_prescribed()) {
            prescribed_evaluator_ = [this, &bcs](double t) {
                bcs.evaluate_prescribed(t, model_->prescribed(), *model_);
            };
        }

        // Ground motions — store for setup_ground_motion_influence()
        for (const auto& gm : bcs.excitations()) {
            ground_motions_.push_back({gm.axis, gm.acceleration, {}});
        }
    }

    /// Register a monitor callback (legacy interface).
    ///
    /// Called after each converged time step with (step, time, U, V).
    /// Prefer set_observer() for the composable observer pipeline.
    void set_monitor(MonitorCallback mc) {
        monitor_callback_ = std::move(mc);
    }

    /// Displacement-dependent residual hook, added to the global residual after
    /// f_int (penalty coupling of embedded bars and end caps).
    void set_residual_hook(InternalResidualHook h) {
        residual_hook_ = std::move(h);
    }
    /// Displacement-dependent Jacobian hook, added to J after K_T + a M + v C.
    void set_jacobian_hook(InternalJacobianHook h) {
        jacobian_hook_ = std::move(h);
    }

    /// Register an observer pipeline.
    ///
    /// The observer receives (StepEvent, ModelT&) on every converged step,
    /// plus lifecycle hooks (on_analysis_start, on_analysis_end).
    /// Any observer-like object (CompositeObserver, DynamicObserverList, or
    /// any class with the three methods) can be passed via make_observer_callback.
    void set_observer(solve::detail::Callbacks<ModelT> obs) {
        observer_ = std::move(obs);
    }

    /// Convenience: register any observer-like object directly.
    /// The object must outlive the analysis.
    template <typename Obs>
    void set_observer(Obs& obs) {
        observer_ = solve::detail::make_callbacks<ModelT>(obs);
    }


    // =================================================================
    //  Setup
    // =================================================================

    void setup() {
        if (is_setup_) return;
        timer_.start("setup");

        DM dm = model_->dm();

        // ── Create vectors (if not already set by set_initial_conditions) ──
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

        // ── Assemble mass matrix ─────────────────────────────────────
        FALL_N_PETSC_CHECK(DMCreateMatrix(dm, M_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(M_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        model_->assemble_mass(M_);

        // ── Assemble damping matrix (if damping is configured) ───────
        if (damping_) {
            // Need initial stiffness for Rayleigh damping
            if (!K0_) assemble_K_0();

            FALL_N_PETSC_CHECK(DMCreateMatrix(dm, C_.ptr()));
            FALL_N_PETSC_CHECK(MatSetOption(C_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
            damping_(M_, K0_, C_);
        }

        // ── Setup ground motion pseudo-force vectors ─────────────────
        if (!ground_motions_.empty()) {
            setup_excitation();
        }

        // ── Create Jacobian matrix ───────────────────────────────────
        FALL_N_PETSC_CHECK(DMCreateMatrix(dm, K_eff_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(K_eff_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));

        // ── Register TS callbacks ────────────────────────────────────
        ctx_ = {this, model_};

        FALL_N_PETSC_CHECK(TSSetI2Function(ts_, r_, I2Function, &ctx_));
        FALL_N_PETSC_CHECK(TSSetI2Jacobian(ts_, K_eff_, K_eff_, I2Jacobian, &ctx_));
        FALL_N_PETSC_CHECK(TSMonitorSet(ts_, Monitor, &ctx_, nullptr));

        // ── Set initial solution ─────────────────────────────────────
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_, v_));

        // ── Apply TS options from command line ───────────────────────
        FALL_N_PETSC_CHECK(TSSetFromOptions(ts_));
        apply_profile();

        is_setup_ = true;
        timer_.stop("setup");
    }


    // =================================================================
    //  Set initial conditions
    // =================================================================

    /// Set initial displacement (global vector).
    void set_initial_displacement(Vec u0_global) {
        if (!u_) {
            DM dm = model_->dm();
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, u_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(u0_global, u_));
    }

    /// Set initial velocity (global vector).
    void set_initial_velocity(Vec v0_global) {
        if (!v_) {
            DM dm = model_->dm();
            FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v_.ptr()));
        }
        FALL_N_PETSC_CHECK(VecCopy(v0_global, v_));
    }

    /// Set initial conditions from a BoundaryConditionSet.
    void set_initial_conditions(const bc::Pattern<dim>& bcs) {
        DM dm = model_->dm();

        if (!u_) FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, u_.ptr()));
        if (!v_) FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, v_.ptr()));
        FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
        FALL_N_PETSC_CHECK(VecSet(v_, 0.0));

        // Apply ICs in local space, then scatter to global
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


    // =================================================================
    //  Single-Step API
    // =================================================================

    /// Advance exactly one time step.
    ///
    /// Calls TSStep(ts_) to advance the TS integrator by one step.
    /// Then explicitly runs the post-step pipeline so step(), step_to(),
    /// and step_n() all behave consistently even when PETSc monitors are not
    /// invoked for manual stepping.
    ///
    /// Returns true if the step converged, false if it diverged.
    bool step() {
        setup();

        // TSStep requires a step budget and won't advance if the TS
        // is already in a "converged" state (e.g. from a previous step).
        // Reset to ITERATING and allow one additional step.
        // Also ensure max_time is large enough to not block the step.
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

        // TS_CONVERGED_ITS means "reached max steps" — that's expected
        // here since we set max_steps = current+1.  Only a negative
        // reason indicates actual divergence.
        return (reason >= 0);
    }

    /// Advance until t >= t_target, respecting the StepDirector if set.
    ///
    /// Returns the StepVerdict that caused the loop to exit:
    ///   - Continue  → reached t_target normally
    ///   - Pause     → a director condition fired before t_target
    ///   - Stop      → a director condition requested termination
    ///
    /// After Pause, call step_to() again (same or new target) to resume.
    solve::StepVerdict step_to(double t_target) {
        return step_to(t_target, director_);
    }

    /// Advance until t >= t_target with an explicit director.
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

            // Evaluate director after step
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

    /// Advance exactly n time steps, respecting the StepDirector if set.
    ///
    /// Returns the StepVerdict (Continue if all n steps completed normally).
    solve::StepVerdict step_n(int n) {
        return step_n(n, director_);
    }

    /// Advance exactly n time steps with an explicit director.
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


    // =================================================================
    //  Runtime Reconfiguration
    // =================================================================

    /// Change the time step size at runtime.
    void set_time_step(double dt) {
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt));
    }

    /// Get the current time step size.
    double time_step() const {
        PetscReal dt;
        TSGetTimeStep(ts_, &dt);
        return dt;
    }

    /// Change the TS type at runtime. Only second-order types work (the analysis
    /// registers I2Function and I2Jacobian), e.g. TSALPHA2. The TS must be set up
    /// again after changing the type.
    void set_integrator(TSType type) {
        FALL_N_PETSC_CHECK(TSSetType(ts_, type));
    }

    /// Set a persistent StepDirector for step_to() / step_n() calls.
    void set_director(solve::StepDirector<ModelT> dir) {
        director_ = std::move(dir);
    }

    void set_commit_rule(bool enabled) { commit_rule_ = enabled; }
    [[nodiscard]] bool commit_rule() const noexcept { return commit_rule_; }

    void set_observer_notifications(bool enabled) {
        notify_ = enabled;
    }

    void commit() {
        Vec U_cur, V_cur;
        FALL_N_PETSC_CHECK(TS2GetSolution(ts_, &U_cur, &V_cur));
        sync_model(U_cur);
        commit_materials(U_cur);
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


    // =================================================================
    //  Solve (batch API — backward compatible)
    // =================================================================

    /// Solve from t = 0 to t = t_final with time step dt.
    ///
    /// Returns true if the solve completed successfully.
    bool solve(double t_final, double dt) {
        setup();

        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt));
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, t_final));
        FALL_N_PETSC_CHECK(TSSetExactFinalTime(ts_, TS_EXACTFINALTIME_MATCHSTEP));

        PetscPrintf(PETSC_COMM_WORLD,
            "\n  ══════════════════════════════════════════════════════════\n"
            "  DynamicAnalysis: solving from t=0 to t=%.6f, dt=%.6e\n"
            "  ══════════════════════════════════════════════════════════\n\n",
            t_final, dt);

        // ── Observer: on_analysis_start ──────────────────────────────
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

        PetscPrintf(PETSC_COMM_WORLD,
            "\n  DynamicAnalysis: %s at t=%.6f after %d steps (reason=%d)\n",
            (reason >= 0) ? "COMPLETED" : "DIVERGED",
            final_time, static_cast<int>(steps), static_cast<int>(reason));

        // Update model state after solve
        timer_.start("post");
        {
            DM dm = model_->dm();
            VecSet(model_->displacement(), 0.0);
            FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, u_, INSERT_VALUES, model_->displacement()));
            FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, u_, INSERT_VALUES, model_->displacement()));
            VecAXPY(model_->displacement(), 1.0, model_->prescribed());
        }
        timer_.stop("post");

        // ── Observer: on_analysis_end ────────────────────────────────
        if (observer_.on_end)
            observer_.on_end(*model_);

        return (reason >= 0);
    }

    /// Solve between arbitrary times [t_start, t_final].
    bool solve(double t_start, double t_final, double dt) {
        setup();

        FALL_N_PETSC_CHECK(TSSetTime(ts_, t_start));
        FALL_N_PETSC_CHECK(TSSetTimeStep(ts_, dt));
        FALL_N_PETSC_CHECK(TSSetMaxTime(ts_, t_final));
        FALL_N_PETSC_CHECK(TSSetExactFinalTime(ts_, TS_EXACTFINALTIME_MATCHSTEP));

        // ── Observer: on_analysis_start ──────────────────────────────
        if (observer_.on_start)
            observer_.on_start(*model_);

        FALL_N_PETSC_CHECK(TSSolve(ts_, u_));

        TSConvergedReason reason;
        FALL_N_PETSC_CHECK(TSGetConvergedReason(ts_, &reason));

        // Update model state
        {
            DM dm = model_->dm();
            VecSet(model_->displacement(), 0.0);
            FALL_N_PETSC_CHECK(DMGlobalToLocalBegin(dm, u_, INSERT_VALUES, model_->displacement()));
            FALL_N_PETSC_CHECK(DMGlobalToLocalEnd(dm, u_, INSERT_VALUES, model_->displacement()));
            VecAXPY(model_->displacement(), 1.0, model_->imposed_solution());
        }

        // ── Observer: on_analysis_end ────────────────────────────────
        if (observer_.on_end)
            observer_.on_end(*model_);

        return (reason >= 0);
    }


    // =================================================================
    //  Post-solve access
    // =================================================================

    Vec solution()  const { return u_; }
    Vec velocity()      const { return v_; }
    Mat mass_matrix()   const { return M_; }
    Mat damping_matrix() const { return C_; }

    // =================================================================
    //  Dynamic-relaxation helpers (relax-to-static per load increment)
    // =================================================================

    /// Kinetic energy ½·vᵀM·v of the current global velocity — the standard
    /// convergence indicator when relaxing a held prescription to a static
    /// equilibrium. Returns 0 if there is no mass/velocity yet.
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

    /// L2 norm of the current global velocity.
    [[nodiscard]] double velocity_norm() const {
        if (!v_) return 0.0;
        PetscReal n = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(v_.get(), NORM_2, &n));
        return static_cast<double>(n);
    }

    /// Zero the velocity while keeping the current displacement, then restart the
    /// integrator so the next step recomputes acceleration from rest. This is the
    /// kinetic-damping move of dynamic relaxation: it drains the accumulated
    /// momentum that would otherwise overshoot the static equilibrium at reversals.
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

    /// Overwrite the global displacement with U_ext (a continuation predictor
    /// guess), zero the velocity, and restart the integrator.  Used by the
    /// dynamic-relaxation driver to seed each increment on the CONTINUOUS branch
    /// (extrapolated DOF trajectory) so the relaxation does not fall onto a
    /// spurious higher-force equilibrium at load reversals.
    void set_displacement(Vec U_ext) {
        setup();
        FALL_N_PETSC_CHECK(VecCopy(U_ext, u_.get()));
        FALL_N_PETSC_CHECK(VecZeroEntries(v_.get()));
        FALL_N_PETSC_CHECK(TS2SetSolution(ts_, u_.get(), v_.get()));
        FALL_N_PETSC_CHECK(TSRestartStep(ts_));
    }

    const util::Timer& timer() const { return timer_; }
          util::Timer& timer()       { return timer_; }

    /// Get current time from TS.
    double time() const {
        PetscReal t;
        TSGetTime(ts_, &t);
        return t;
    }

    /// Get current step number from TS.
    PetscInt num_steps() const {
        PetscInt s;
        TSGetStepNumber(ts_, &s);
        return s;
    }

    /// Get the displacement at a specific node (from current global U_).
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

    /// Get a snapshot of the current analysis state.
    /// The returned Vecs are borrowed — valid only while this object lives.
    solve::Handoff handoff() const {
        return solve::Handoff{
            .displacement = u_,
            .velocity     = v_,
            .time         = time(),
            .step         = num_steps()
        };
    }


    // =================================================================
    //  Constructors / Destructor
    // =================================================================

    explicit DynamicAnalysis(ModelT* model) : model_{model} {
        FALL_N_PETSC_CHECK(TSCreate(PETSC_COMM_WORLD, ts_.ptr()));
        FALL_N_PETSC_CHECK(TSSetDM(ts_, model_->dm()));

        // Default: generalized-α (optimal for structural dynamics)
        FALL_N_PETSC_CHECK(TSSetType(ts_, TSALPHA2));
    }

    DynamicAnalysis() = default;

    ~DynamicAnalysis() = default;

    // Neither copyable nor movable.  setup() registers &ctx_ (which holds
    // `this`) as the context of the TS I2Function, I2Jacobian and monitor,
    // and set_boundary_conditions() stores lambdas that capture `this`.
    // Build the analysis in place from the model.
    DynamicAnalysis(const DynamicAnalysis&)            = delete;
    DynamicAnalysis& operator=(const DynamicAnalysis&) = delete;
    DynamicAnalysis(DynamicAnalysis&&)                 = delete;
    DynamicAnalysis& operator=(DynamicAnalysis&&)      = delete;
};


} // namespace fall_n

#endif // FALL_N_SRC_ANALYSIS_DYNAMIC_ANALYSIS_HH
