// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Experimental arc-length continuation under a load-proportional force f_ext = λ f_ref:
/// solve::ArcLength traces an equilibrium path through limit points with the normal-plane or
/// the spherical constraint of solve::ArcConstraint, and solve::ArcReport records one step
/// [Riks1979_IncrementalSnappingBuckling] [Crisfield1991_NLFEA_Vol1]. The arc-length system of
/// solve::bordered::linearize, solved by solve::bordered::newton, is the checked alternative.

#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include <petscksp.h>
#include <petscmat.h>
#include <petscvec.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/Model.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/Error.hh>
#include <fall_n/util/log.hh>
#include <fall_n/solve/Control.hh>

namespace fall_n::solve {

/// Outcome of one arc-length step of solve::ArcLength.
///
/// A failed step is rolled back before the report is filled, so lambda is then the load
/// parameter of the last converged state and dlambda is 0.
struct ArcReport {
    /// True when the corrector met the residual tolerance; only such a step is committed.
    bool converged{false};
    double lambda{0.0};  ///< load parameter λ after the step, or after the rollback [-]
    double dlambda{0.0}; ///< load increment Δλ of the step; 0 after a failed step [-]
    /// √(‖Δu‖² + ψ²Δλ²‖f_ref‖²) of the step, [L] when ψ is in [L/F]. With the spherical
    /// constraint and a converged step it equals the requested Δℓ unless a negative
    /// discriminant was set to 0; with the normal plane it may differ. After a failed step it
    /// combines the displacement increment of the failed attempt with Δλ = 0, so it measures no
    /// state the solver holds (known limitation).
    double arc_length{0.0};
    /// Corrector iterations whose residual and tangent were assembled, the predicted state
    /// included. A converged step applied one correction fewer; 0 when the first assembly threw
    /// fall_n::DomainError.
    int num_iter{0};
    double residual_norm{0.0}; ///< ‖R‖₂ at the last evaluated iterate [F]
};

/// Experimental arc-length solver for a Model under a load-proportional external force.
///
/// \warning Experimental. It has no driver and a single smoke test, its linear solver lives on
/// PETSC_COMM_SELF (one rank only) and solve_n_steps() does not compile when instantiated (see
/// there).
///
/// The external force is f_ext = λ f_ref with f_ref the nodal loads of the model (or the vector
/// given to set_reference_force()); prescribed displacements enter at their full value and are
/// not scaled by λ. The residual is R(u, λ) = f_int(u) − λ f_ref. Each step adds one increment
/// (Δu, Δλ) measured in the scaled norm ‖(Δu, Δλ)‖² = ‖Δu‖² + ψ²Δλ²‖f_ref‖², where ψ [L/F]
/// weighs the load term (ψ = 0 leaves a displacement-only norm, the cylindrical form)
/// [Crisfield1991_NLFEA_Vol1].
///
/// Predictor: K_T δu_f = f_ref at the last converged state, Δλ₀ = s Δℓ / √(δu_f·δu_f +
/// ψ²‖f_ref‖²), Δu₀ = Δλ₀ δu_f, so the predictor lies on the sphere of radius Δℓ. The sign s
/// is +1 on the first step and the sign of Δu_prev·δu_f afterwards, with Δu_prev the
/// displacement increment of the previous call.
///
/// Corrector: each iteration solves the two systems K_T δu_R = −R and K_T δu_f = f_ref with the
/// same factorization (the two-right-hand-side split of Batoz and Dhatt, 1979), sets
/// δu = δu_R + δλ δu_f and takes δλ from the constraint of solve::ArcConstraint:
/// - normal_plane: Δu·δu + ψ²Δλ δλ ‖f_ref‖² = 0, that is
///   δλ = −Δu·δu_R / (Δu·δu_f + ψ²Δλ‖f_ref‖²), with (Δu, Δλ) the increment accumulated so far
///   in the step. The plane is updated after every correction (the updated normal plane of
///   Ramm, 1981); Δℓ enters only through the predictor.
/// - spherical: ‖Δu + δu‖² + ψ²(Δλ + δλ)²‖f_ref‖² = Δℓ², the quadratic a δλ² + b δλ + c = 0
///   with a = δu_f·δu_f + ψ²‖f_ref‖², b = 2 v·δu_f + 2ψ²Δλ‖f_ref‖²,
///   c = v·v + ψ²Δλ²‖f_ref‖² − Δℓ² and v = Δu + δu_R [Crisfield1991_NLFEA_Vol1].
///   Deviation from [Crisfield1991_NLFEA_Vol1]: the root with the smaller |δλ| is taken instead
///   of the one closest in angle to the previous increment, and a negative discriminant is set
///   to 0 without notice, so the step then leaves the sphere.
///
/// The step converges when ‖R‖₂ < atol or ‖R‖₂ / ‖R₀‖₂ < rtol, with R₀ the residual at the
/// predicted state; the constraint is not part of the test. The residual is tested before each
/// correction, so the last correction of a step that runs out of iterations is never tested.
/// Only a converged step commits the material state; a failed one rolls back u and λ and
/// reverts the trial state of the elements.
///
/// The solver is built in place from a reference to the model, keeps its address, and is
/// neither default-constructible, copyable nor movable. The model must outlive it (not
/// checked). The template argument deduces from the model:
///
/// \code
/// solve::ArcLength arc{model};  // solve::ArcLength<decltype(model)>
/// \endcode
///
/// \tparam ModelType  model that the solver drives, a Model; its element type, space,
///                    dimension and DOF count fix the solver
template <typename ModelType>
class ArcLength {
public:
    /// Model type that the solver drives, ModelType.
    using model_type = ModelType;
    /// Element type stored by the model.
    using element_type = typename ModelType::element_type;
    /// Adds a term to the local internal force: (u_local, f_int_local, dm), called after the
    /// element loop and before the local-to-global scatter.
    using ResidualHook = std::function<void(Vec, Vec, DM)>;
    /// Adds a term to the global residual: (u_local, R_global, dm), called after the scatter
    /// and before the vector assembly and the subtraction of λ f_ref.
    using GlobalResidualHook = std::function<void(Vec, Vec, DM)>;
    /// Adds a term to the tangent stiffness: (u_local, K_T, dm), called after the element loop
    /// and before the matrix assembly.
    using JacobianHook = std::function<void(Vec, Mat, DM)>;

private:
    /// Model the solver drives; not owned, never null, must outlive the solver.
    ModelType* model_;

    // PETSc objects, owned and destroyed by destroy().
    Vec u_{nullptr};     ///< global displacement u on the free DOFs [L]
    Vec R_{nullptr};     ///< residual R = f_int − λ f_ref; also holds −R before a solve [F]
    Vec f_ref_{nullptr}; ///< reference external force f_ref, unscaled [F]
    Vec f_ext_{nullptr}; ///< current external force λ f_ref [F]
    Mat K_{nullptr};     ///< tangent stiffness K_T [F/L]
    KSP ksp_{nullptr};   ///< direct LU solver for K_T x = b

    // Work vectors of the corrector.
    Vec du_R_{nullptr};         ///< residual correction δu_R = −K_T⁻¹ R [L]
    Vec delta_u_f_{nullptr};    ///< load sensitivity δu_f = K_T⁻¹ f_ref [L]
    Vec delta_u_step_{nullptr}; ///< displacement increment Δu accumulated in the step [L]
    Vec u_trial_{nullptr};      ///< u at the start of the step, restored on failure [L]

    // Path state.
    double lambda_{0.0};            ///< current load parameter λ [-]
    double delta_lambda_step_{0.0}; ///< load increment Δλ accumulated in the step [-]
    double delta_lambda_prev_{0.0}; ///< Δλ of the last converged step; 0 until one converges [-]

    // Configuration.
    ArcConstraint variant_{ArcConstraint::normal_plane}; ///< constraint of the corrector
    double delta_ell_{1.0};                              ///< arc length Δℓ of a step [L]
    double psi_{1.0};                                    ///< load scaling ψ of the arc norm [L/F]
    double f_ref_sq_{0.0}; ///< ‖f_ref‖², cached by setup() and set_reference_force() [F²]

    int max_iter_{50};   ///< maximum residual evaluations of the corrector per step
    double rtol_{1e-6};  ///< tolerance on ‖R‖₂ / ‖R₀‖₂ [-]
    double atol_{1e-10}; ///< tolerance on ‖R‖₂ [F]

    // Coupling hooks with the signatures of NonlinearAnalysis. They carry residual terms that
    // live outside the element loop, such as the penalty tie between embedded rebar and its host
    // in XFEM models. Empty hooks are skipped.
    ResidualHook residual_hook_{};     ///< see ResidualHook
    GlobalResidualHook global_hook_{}; ///< see GlobalResidualHook
    JacobianHook jacobian_hook_{};     ///< see JacobianHook

    bool is_setup_{false}; ///< true once setup() has created the PETSc objects

    /// Assembles R(u, λ) = f_int(u) − λ f_ref into R_ at the current u_ and f_ext_.
    ///
    /// \throws fall_n::DomainError when a trial state leaves a material's domain; the local
    ///         vectors go back to the DM all the same.
    void assemble_residual()
    {
        DM dm = model_->dm();

        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, u_, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

        petsc::DMLocalVector f_int_lease{dm};
        Vec f_int_local = f_int_lease;
        FALL_N_PETSC_CHECK(VecSet(f_int_local, 0.0));

        for (auto& elem : model_->elements())
            elem.add_internal_force(u_local, f_int_local);

        if (residual_hook_)
            residual_hook_(u_local, f_int_local, dm);

        FALL_N_PETSC_CHECK(VecSet(R_, 0.0));
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, f_int_local, ADD_VALUES, R_));
        if (global_hook_)
            global_hook_(u_local, R_, dm);
        FALL_N_PETSC_CHECK(VecAssemblyBegin(R_));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(R_));
        FALL_N_PETSC_CHECK(VecAXPY(R_, -1.0, f_ext_)); // R = f_int − λ·f_ref
    }

    /// Assembles the tangent stiffness K_T(u) into K_ at the current u_.
    ///
    /// \throws fall_n::DomainError when a trial state leaves a material's domain; the matrix is
    ///         then left half assembled.
    void assemble_tangent()
    {
        DM dm = model_->dm();
        FALL_N_PETSC_CHECK(MatZeroEntries(K_));

        petsc::DMLocalVector u_local_lease{dm};
        Vec u_local = u_local_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, u_, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

        for (auto& elem : model_->elements())
            elem.add_K_T(u_local, K_);

        if (jacobian_hook_)
            jacobian_hook_(u_local, K_, dm);

        FALL_N_PETSC_CHECK(MatAssemblyBegin(K_, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(K_, MAT_FINAL_ASSEMBLY));
    }

    /// Commits the material state of every element at the current u_ (Model::commit) and copies
    /// the local displacement, prescribed values included, into the model's displacement vector.
    void commit_materials()
    {
        DM dm = model_->dm();

        Vec u_local;
        FALL_N_PETSC_CHECK(DMGetLocalVector(dm, &u_local));
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(DMGlobalToLocal(dm, u_, INSERT_VALUES, u_local));
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

        model_->commit(u_local);

        FALL_N_PETSC_CHECK(VecCopy(u_local, model_->displacement()));
        FALL_N_PETSC_CHECK(DMRestoreLocalVector(dm, &u_local));
    }

    /// Destroys the owned PETSc objects and sets their handles to null.
    void destroy()
    {
        auto safe_destroy = [](auto& obj, auto fn) {
            if (obj) {
                fn(&obj);
                obj = nullptr;
            }
        };
        safe_destroy(u_, VecDestroy);
        safe_destroy(R_, VecDestroy);
        safe_destroy(f_ref_, VecDestroy);
        safe_destroy(f_ext_, VecDestroy);
        safe_destroy(du_R_, VecDestroy);
        safe_destroy(delta_u_f_, VecDestroy);
        safe_destroy(delta_u_step_, VecDestroy);
        safe_destroy(u_trial_, VecDestroy);
        safe_destroy(K_, MatDestroy);
        safe_destroy(ksp_, KSPDestroy);
    }

public:
    /// Binds the solver to a model; PETSc objects are created by setup().
    ///
    /// \param model  model to drive; not owned, must outlive the solver
    explicit ArcLength(ModelType& model) : model_{std::addressof(model)} {}

    /// A solver needs a model.
    ArcLength() = delete;

    /// Destroys the owned PETSc objects.
    ~ArcLength() { destroy(); }

    /// Not copyable: the solver owns PETSc objects.
    ArcLength(const ArcLength&) = delete;
    /// Not copyable: the solver owns PETSc objects.
    ArcLength& operator=(const ArcLength&) = delete;

    /// Not movable, like the other analyses: built in place from the model.
    ArcLength(ArcLength&&) = delete;
    /// Not movable, like the other analyses: built in place from the model.
    ArcLength& operator=(ArcLength&&) = delete;

    /// Sets the arc length Δℓ of each step.
    /// \param dell  arc length in the scaled norm ‖Δu‖² + ψ²Δλ²‖f_ref‖² [L]; not checked
    void set_arc_length(double dell) { delta_ell_ = dell; }
    /// Sets the load scaling ψ of the arc norm.
    /// \param p  ψ [L/F]; 0 gives a displacement-only norm; default 1
    void set_psi(double p) { psi_ = p; }
    /// Selects the corrector constraint, ArcConstraint::normal_plane by default.
    void set_variant(ArcConstraint v) { variant_ = v; }
    /// Sets the maximum number of residual evaluations of the corrector per step (default 50).
    void set_max_iterations(int n) { max_iter_ = n; }
    /// Sets the convergence tolerances of the corrector.
    /// \param rtol  bound on ‖R‖₂ / ‖R₀‖₂, R₀ the residual of the predicted state [-]
    /// \param atol  bound on ‖R‖₂ [F]
    void set_tolerances(double rtol, double atol)
    {
        rtol_ = rtol;
        atol_ = atol;
    }
    /// Installs the hook that adds a term to the local internal force (see ResidualHook).
    void set_residual_hook(ResidualHook hook) { residual_hook_ = std::move(hook); }
    /// Installs the hook that adds a term to the global residual (see GlobalResidualHook).
    void set_global_hook(GlobalResidualHook hook) { global_hook_ = std::move(hook); }
    /// Installs the hook that adds a term to the tangent stiffness (see JacobianHook).
    void set_jacobian_hook(JacobianHook hook) { jacobian_hook_ = std::move(hook); }

    /// Current load parameter λ [-].
    [[nodiscard]] double lambda() const noexcept { return lambda_; }

    /// Sets the model up (Model::setup, which does nothing when it has run), creates the
    /// vectors, the tangent and the LU solver on the model's DM, sets u = 0 and takes f_ref
    /// from the model's nodal loads. Does nothing when already set up; step() and
    /// solve_n_steps() call it.
    ///
    /// The KSP is created on PETSC_COMM_SELF with type preonly and an LU preconditioner, then
    /// reads the PETSc options database without a prefix, so -ksp_* and -pc_* options apply.
    /// \pre the loads of the model are added, since f_ref is read here (not checked)
    void setup()
    {
        if (is_setup_)
            return;

        model_->setup();
        DM dm = model_->dm();

        FALL_N_PETSC_CHECK(DMCreateGlobalVector(dm, &u_));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, &R_));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, &f_ref_));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, &f_ext_));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, &du_R_));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, &delta_u_f_));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, &delta_u_step_));
        FALL_N_PETSC_CHECK(VecDuplicate(u_, &u_trial_));

        FALL_N_PETSC_CHECK(DMCreateMatrix(dm, &K_));
        FALL_N_PETSC_CHECK(MatSetOption(K_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));

        FALL_N_PETSC_CHECK(VecSet(u_, 0.0));

        // The reference force is the model's local load vector summed into the global layout.
        FALL_N_PETSC_CHECK(VecSet(f_ref_, 0.0));
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, model_->loads(), ADD_VALUES, f_ref_));
        FALL_N_PETSC_CHECK(VecDot(f_ref_, f_ref_, &f_ref_sq_));

        // Direct solve: preonly with LU.
        FALL_N_PETSC_CHECK(KSPCreate(PETSC_COMM_SELF, &ksp_));
        KSPSetType(ksp_, KSPPREONLY);
        PC pc;
        FALL_N_PETSC_CHECK(KSPGetPC(ksp_, &pc));
        PCSetType(pc, PCLU);
        FALL_N_PETSC_CHECK(KSPSetFromOptions(ksp_));

        is_setup_ = true;
    }

    /// Replaces f_ref by a given global vector, for models whose loads are not in loads().
    ///
    /// \param f_ref  global vector in the layout of the model's DM [F]; copied, not owned
    /// \pre setup() has run (not checked). Before it the copy is skipped and setup() then takes
    ///      f_ref from the model's loads.
    void set_reference_force(Vec f_ref)
    {
        if (f_ref_)
            FALL_N_PETSC_CHECK(VecCopy(f_ref, f_ref_));
        FALL_N_PETSC_CHECK(VecDot(f_ref_, f_ref_, &f_ref_sq_));
    }

    /// Advances the path by one arc-length step: predictor, then the corrector of the class
    /// description.
    ///
    /// u and λ are updated in place. On convergence the material state is committed at the
    /// converged u, the model's displacement is updated and Δλ is kept for the sign of the next
    /// predictor.
    /// On failure u and λ go back to the start of the step and the elements revert their trial
    /// state; a fall_n::DomainError from the corrector counts as a failure and is not raised.
    /// \return the report of the step
    /// \throws fall_n::DomainError when the tangent at the start of the step leaves a material's
    ///         domain; this happens before the predictor, so u and λ are unchanged
    ArcReport step()
    {
        setup();

        ArcReport result;

        // 1. Tangent at the last converged state.
        FALL_N_PETSC_CHECK(VecCopy(f_ref_, f_ext_));
        FALL_N_PETSC_CHECK(VecScale(f_ext_, lambda_));
        assemble_tangent();
        FALL_N_PETSC_CHECK(KSPSetOperators(ksp_, K_, K_));

        // 2. Load sensitivity K_T δu_f = f_ref.
        FALL_N_PETSC_CHECK(KSPSolve(ksp_, f_ref_, delta_u_f_));

        // 3. Predictor on the sphere of radius Δℓ.
        double duf_dot_duf;
        FALL_N_PETSC_CHECK(VecDot(delta_u_f_, delta_u_f_, &duf_dot_duf));

        double denom = duf_dot_duf + psi_ * psi_ * f_ref_sq_;
        double abs_dlam = (denom > 1e-30) ? delta_ell_ / std::sqrt(denom) : delta_ell_;

        // Sign of the predictor. delta_u_step_ is never null after setup(), so the else
        // branch does not run; the test reads the displacement increment of the previous call,
        // which after a failed step is the failed attempt's (known limitation).
        double sign = 1.0;
        if (delta_lambda_prev_ != 0.0) {
            if (delta_u_step_) {
                double dot;
                FALL_N_PETSC_CHECK(VecDot(delta_u_step_, delta_u_f_, &dot));
                sign = (dot >= 0.0) ? 1.0 : -1.0;
            } else {
                sign = (delta_lambda_prev_ > 0.0) ? 1.0 : -1.0;
            }
        }

        double dlambda_pred = sign * abs_dlam;

        // Start of the step, restored on failure.
        FALL_N_PETSC_CHECK(VecCopy(u_, u_trial_));
        double lambda_snapshot = lambda_;

        // Predicted increment Δu₀ = Δλ₀ δu_f.
        FALL_N_PETSC_CHECK(VecSet(delta_u_step_, 0.0));
        FALL_N_PETSC_CHECK(VecAXPY(delta_u_step_, dlambda_pred, delta_u_f_));
        FALL_N_PETSC_CHECK(VecAXPY(u_, 1.0, delta_u_step_));
        delta_lambda_step_ = dlambda_pred;
        lambda_ += dlambda_pred;

        // External force at the predicted λ.
        FALL_N_PETSC_CHECK(VecCopy(f_ref_, f_ext_));
        FALL_N_PETSC_CHECK(VecScale(f_ext_, lambda_));

        // 4. Corrector.
        bool converged = false;
        try {
            converged = correct_(result);
        } catch (const DomainError&) {
            // A trial state left a material's domain: the step fails and is
            // rolled back below. The tangent may be half assembled.
            FALL_N_PETSC_CHECK(MatAssemblyBegin(K_, MAT_FINAL_ASSEMBLY));
            FALL_N_PETSC_CHECK(MatAssemblyEnd(K_, MAT_FINAL_ASSEMBLY));
        }

        // 5. Commit or roll back.
        if (converged) {
            commit_materials();
            delta_lambda_prev_ = delta_lambda_step_;
        } else {
            FALL_N_PETSC_CHECK(VecCopy(u_trial_, u_));
            lambda_ = lambda_snapshot;
            delta_lambda_step_ = 0.0;
            model_->revert();
        }

        result.converged = converged;
        result.lambda = lambda_;
        result.dlambda = delta_lambda_step_;

        // Length of the increment in the scaled norm (see ArcReport::arc_length).
        double du_norm;
        FALL_N_PETSC_CHECK(VecNorm(delta_u_step_, NORM_2, &du_norm));
        result.arc_length = std::sqrt(du_norm * du_norm + psi_ * psi_ * delta_lambda_step_ *
                                                              delta_lambda_step_ * f_ref_sq_);

        return result;
    }

private:
    /// Corrector of step(): Newton on R under the arc constraint, from the predicted state.
    ///
    /// Fills result.residual_norm and result.num_iter at every residual evaluation.
    /// \return true when ‖R‖₂ < atol or ‖R‖₂ / ‖R₀‖₂ < rtol within max_iter evaluations
    /// \throws fall_n::DomainError when a trial state leaves a material's domain
    bool correct_(ArcReport& result)
    {
        bool converged = false;
        double R_norm0 = 0.0;
        double duf_dot_duf = 0.0;

        for (int iter = 0; iter < max_iter_; ++iter) {
            // Residual and tangent at the current iterate.
            assemble_residual();
            assemble_tangent();
            FALL_N_PETSC_CHECK(KSPSetOperators(ksp_, K_, K_));

            // Convergence test, relative to the residual of the predicted state.
            double R_norm;
            FALL_N_PETSC_CHECK(VecNorm(R_, NORM_2, &R_norm));
            if (iter == 0)
                R_norm0 = R_norm;

            result.residual_norm = R_norm;
            result.num_iter = iter + 1;

            if (R_norm < atol_ || (R_norm0 > 0.0 && R_norm / R_norm0 < rtol_)) {
                converged = true;
                break;
            }

            // Two solves with the same factorization:
            //   K_T δu_R = −R,   K_T δu_f = f_ref.
            FALL_N_PETSC_CHECK(VecScale(R_, -1.0));
            FALL_N_PETSC_CHECK(KSPSolve(ksp_, R_, du_R_));
            FALL_N_PETSC_CHECK(KSPSolve(ksp_, f_ref_, delta_u_f_));

            // δλ from the constraint.
            double dlambda_corr = 0.0;

            if (variant_ == ArcConstraint::normal_plane) {
                // Δu·(δu_R + δλ δu_f) + ψ²Δλ δλ ‖f_ref‖² = 0; δλ stays 0 when the
                // denominator vanishes.
                double dU_dot_duR, dU_dot_duf;
                FALL_N_PETSC_CHECK(VecDot(delta_u_step_, du_R_, &dU_dot_duR));
                FALL_N_PETSC_CHECK(VecDot(delta_u_step_, delta_u_f_, &dU_dot_duf));

                double den = dU_dot_duf + psi_ * psi_ * delta_lambda_step_ * f_ref_sq_;
                if (std::abs(den) > 1e-30)
                    dlambda_corr = -dU_dot_duR / den;
            } else {
                // Spherical: a δλ² + b δλ + c = 0 (see the class description).
                FALL_N_PETSC_CHECK(VecDot(delta_u_f_, delta_u_f_, &duf_dot_duf));

                // v = Δu + δu_R, in a vector created and destroyed in each iteration.
                Vec v;
                FALL_N_PETSC_CHECK(VecDuplicate(du_R_, &v));
                FALL_N_PETSC_CHECK(VecCopy(delta_u_step_, v));
                FALL_N_PETSC_CHECK(VecAXPY(v, 1.0, du_R_));

                double v_dot_v, v_dot_duf;
                FALL_N_PETSC_CHECK(VecDot(v, v, &v_dot_v));
                FALL_N_PETSC_CHECK(VecDot(v, delta_u_f_, &v_dot_duf));
                FALL_N_PETSC_CHECK(VecDestroy(&v));

                double a = duf_dot_duf + psi_ * psi_ * f_ref_sq_;
                double b = 2.0 * v_dot_duf + 2.0 * psi_ * psi_ * delta_lambda_step_ * f_ref_sq_;
                double c = v_dot_v +
                           psi_ * psi_ * delta_lambda_step_ * delta_lambda_step_ * f_ref_sq_ -
                           delta_ell_ * delta_ell_;

                // Deviation from [Crisfield1991_NLFEA_Vol1]: a negative discriminant is set to
                // 0 and the root with the smaller |δλ| is kept (see the class description).
                double disc = b * b - 4.0 * a * c;
                if (disc < 0.0)
                    disc = 0.0;
                double sq = std::sqrt(disc);
                double s1 = (-b + sq) / (2.0 * a);
                double s2 = (-b - sq) / (2.0 * a);
                dlambda_corr = (std::abs(s1) < std::abs(s2)) ? s1 : s2;
            }

            // u += δu_R + δλ δu_f, and the same for the step increment.
            FALL_N_PETSC_CHECK(VecAXPY(u_, 1.0, du_R_));
            FALL_N_PETSC_CHECK(VecAXPY(u_, dlambda_corr, delta_u_f_));

            FALL_N_PETSC_CHECK(VecAXPY(delta_u_step_, 1.0, du_R_));
            FALL_N_PETSC_CHECK(VecAXPY(delta_u_step_, dlambda_corr, delta_u_f_));

            delta_lambda_step_ += dlambda_corr;
            lambda_ += dlambda_corr;

            // External force at the corrected λ.
            FALL_N_PETSC_CHECK(VecCopy(f_ref_, f_ext_));
            FALL_N_PETSC_CHECK(VecScale(f_ext_, lambda_));
        }

        return converged;
    }

public:
    /// Runs up to n_steps calls of step(), logging one line per step (util::Level::info), and
    /// stops at the first step that does not converge, which it logs as a warning.
    ///
    /// \param n_steps  number of steps to attempt
    /// \return the reports of the attempted steps, the failed one included
    std::vector<ArcReport> solve_n_steps(int n_steps)
    {
        setup();
        std::vector<ArcReport> results;
        results.reserve(n_steps);

        for (int i = 0; i < n_steps; ++i) {
            auto r = step();
            results.push_back(r);

            util::info("solve::ArcLength",
                       "Arc-length step {}/{}: λ={:.6f}  Δλ={:.3e}  iter={}  converged={}", i + 1,
                       n_steps, r.lambda, r.dlambda, r.num_iter, r.converged ? "yes" : "no");

            if (!r.converged) {
                util::warning("solve::ArcLength", "Arc-length diverged at step {} — stopping.",
                              i + 1);
                break;
            }
        }
        return results;
    }

    /// Global displacement vector u on the free DOFs [L]; owned by the solver, null before
    /// setup(). Prescribed values are not in it.
    [[nodiscard]] Vec solution() const noexcept { return u_; }
    /// Reference external force f_ref in the global layout [F]; owned by the solver, null
    /// before setup().
    [[nodiscard]] Vec reference_force() const noexcept { return f_ref_; }
};

} // namespace fall_n::solve
