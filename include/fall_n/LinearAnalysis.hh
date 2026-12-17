#pragma once

/// \file
/// fall_n::LinearAnalysis, the linear static analysis: it assembles the stiffness K and the
/// load vector of a Model on the free degrees of freedom and solves K u = f with a PETSc KSP,
/// by default a direct LU factorization [PETScUsersManual2026],
/// [bathe2014_FiniteElementProcedures].

#include <cstddef>
#include <petscksp.h>

#include <fall_n/Model.hh>
#include <fall_n/petsc/ksp.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/solve/Route.hh>
#include <fall_n/solve/Profile.hh>

namespace fall_n {

/// Linear static analysis of a Model: one assembly of K u = f and one KSP solve.
///
/// Prescribed values. The PETSc section removes the constrained degrees of freedom from the
/// global vectors, so the unknowns are the free values u_f, and with u_c the prescribed
/// values the system is
///
///     K_ff u_f = f_f − K_fc u_c .
///
/// The term K_fc u_c is the internal force of the elements evaluated at the local field that
/// holds only the prescribed values, scattered to the free degrees of freedom. That is how
/// NonlinearAnalysis forms its residual at u = 0. For the linear elements this analysis is
/// meant for, the internal force of a field is K_e times that field, so the term is exactly
/// K_fc u_c [bathe2014_FiniteElementProcedures].
///
/// Linear solver. The KSP starts with the linear part of the default solver profile
/// (solve::Profile with KSPPREONLY and PCLU, a direct LU factorization). The PETSc options
/// database is read after it, so -ksp_type, -pc_type and the KSP tolerances given there
/// replace it [PETScUsersManual2026]. The KSP keeps the DM of the model but builds neither its
/// operator nor its vectors from it (petsc::ignore_dm).
///
/// Every solve() builds its vectors and matrix afresh from the current loads and prescribed
/// values. A converged solve copies u_f plus the prescribed values into the displacement of
/// the model and recomputes the strains of its material points. It calls no commit() on the
/// elements, so the committed material state does not change.
///
/// The analysis keeps a pointer to the model, which must outlive it (not checked). It is
/// built in place from that pointer and is neither copyable nor movable.
///
/// \tparam MaterialPolicy   constitutive space of the material; it fixes dim
/// \tparam KinematicPolicy  kinematic formulation of the elements, kin::SmallStrain by default
/// \tparam ndofs            degrees of freedom per node, MaterialPolicy::dim by default
/// \tparam ElemPolicy       element storage policy of the Model, SingleElementPolicy or
///                          MultiElementPolicy; by default a std::vector of elem::Continuum
template <typename MaterialPolicy,
          typename KinematicPolicy = kin::SmallStrain,
          std::size_t ndofs = MaterialPolicy::dim,
          typename ElemPolicy = SingleElementPolicy<elem::Continuum<MaterialPolicy, ndofs, KinematicPolicy>>>
class LinearAnalysis
{
    /// Model type that the analysis solves.
    using ModelT = Model<MaterialPolicy, KinematicPolicy, ndofs, ElemPolicy>;
    /// Spatial dimension of the material, MaterialPolicy::dim.
    static constexpr auto dim = MaterialPolicy::dim;

    ModelT* model_{nullptr};       ///< model being solved; not owned
    petsc::OwnedKSP solver_{};     ///< linear solver, created by the constructor

    petsc::OwnedMat K_{};          ///< global stiffness K on the free degrees of freedom
    /// Solution u_f [L] and right-hand side f_f − K_fc u_c [F] on the free degrees of freedom.
    ///
    /// For frames, rotations are in [rad] and moments in [F·L].
    petsc::OwnedVec u_{}, f_{};

    /// KSP convergence reason of the last solve; KSP_CONVERGED_ITERATING before the first.
    KSPConvergedReason reason_{KSP_CONVERGED_ITERATING};

    /// Wall-clock time of the stages "setup", "assembly", "solve" and "commit" of solve().
    util::Timer timer_;

public:
    /// Model type that the analysis solves.
    using model_type = ModelT;
    /// Element type stored by the model.
    using element_type = typename ModelT::element_type;
    /// Compile-time tag of the solution route of this analysis, the linear static route.
    using analysis_route_tag =
        solve::AnalysisRouteTag<solve::AnalysisRouteKind::linear_static>;
    /// Solution route of this analysis, AnalysisRouteKind::linear_static.
    static constexpr solve::AnalysisRouteKind analysis_route_kind =
        solve::AnalysisRouteKind::linear_static;
    /// Support record of the linear static route, as solve/Route.hh declares it.
    ///
    /// It lists the support level, the evidence and the step-control capabilities.
    static constexpr solve::AnalysisRouteAuditScope analysis_route_audit_scope =
        solve::canonical_analysis_route_audit_scope(analysis_route_kind);

    /// Timer with the wall-clock time of the stages of solve().
    const util::Timer& timer() const { return timer_; }
    /// Timer with the wall-clock time of the stages of solve(), writable.
          util::Timer& timer()       { return timer_; }

    /// Model that the analysis solves, as a non-owning pointer.
    auto model() const { return model_; }

    /// KSP reason of the last solve; KSP_CONVERGED_ITERATING before the first.
    [[nodiscard]] KSPConvergedReason converged_reason() const noexcept { return reason_; }

    /// Creates the global vectors u and f with the layout of the DM, both zero.
    ///
    /// A stage of solve(), which builds its system afresh: reset() releases the vectors of the
    /// previous solve before PETSc writes the handles of this one.
    void create_vectors(){
        u_.reset();
        f_.reset();
        FALL_N_PETSC_CHECK(DMCreateGlobalVector(model_->dm(), u_.ptr()));
        FALL_N_PETSC_CHECK(VecDuplicate(u_.get(), f_.ptr()));
        FALL_N_PETSC_CHECK(VecSet(u_.get(), 0.0));
        FALL_N_PETSC_CHECK(VecSet(f_.get(), 0.0));
    }

    /// Creates the matrix K with the layout of the DM, zero.
    ///
    /// A stage of solve(); it releases the matrix of the previous solve first. The matrix
    /// accepts nonzeros outside its preallocation.
    void create_matrix(){
        K_.reset();
        FALL_N_PETSC_CHECK(DMCreateMatrix(model_->dm(), K_.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(K_.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        FALL_N_PETSC_CHECK(MatZeroEntries(K_.get()));
    }

    /// Adds the right-hand side f_ext − f_int(u_c) on the free degrees of freedom into f.
    ///
    /// f_ext is the nodal load of the model (Model::loads()). f_int(u_c) is the internal force
    /// of the elements at the local field that holds only the prescribed values u_c, the same
    /// assembly as the residual of NonlinearAnalysis at u = 0, scattered so that only the free
    /// degrees of freedom remain. It is skipped when no rank holds a prescribed value.
    ///
    /// \pre create_vectors() has run, so f exists (not checked).
    void assemble_rhs(){
        DM dm = model_->dm();
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, model_->loads(), ADD_VALUES, f_.get()));

        if (!has_imposed_values()) return;

        // Internal forces of the elements at the prescribed field into a local vector, then
        // a scatter that keeps only the free degrees of freedom.
        Vec f_int_local;
        FALL_N_PETSC_CHECK(DMGetLocalVector(dm, &f_int_local));
        FALL_N_PETSC_CHECK(VecSet(f_int_local, 0.0));
        for (auto& element : model_->elements()) {
            element.add_internal_force(model_->prescribed(), f_int_local);
        }

        Vec f_int;
        FALL_N_PETSC_CHECK(DMGetGlobalVector(dm, &f_int));
        FALL_N_PETSC_CHECK(VecSet(f_int, 0.0));
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, f_int_local, ADD_VALUES, f_int));
        FALL_N_PETSC_CHECK(VecAXPY(f_.get(), -1.0, f_int));

        FALL_N_PETSC_CHECK(DMRestoreGlobalVector(dm, &f_int));
        FALL_N_PETSC_CHECK(DMRestoreLocalVector(dm, &f_int_local));
    }

    /// True when any rank holds a non-zero prescribed value.
    ///
    /// The maximum of ‖u_c‖_∞ is reduced over the communicator of the DM, so every rank takes
    /// the same branch of assemble_rhs(), whose scatter is collective. Without prescribed
    /// values the right-hand side is the nodal load alone.
    ///
    /// \return true when the largest prescribed value in absolute value is above zero
    [[nodiscard]] bool has_imposed_values(){
        PetscReal local_max = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(model_->prescribed(), NORM_INFINITY, &local_max));
        const PetscReal local_range[2] = {local_max, local_max};
        PetscReal global_range[2] = {0.0, 0.0};
        FALL_N_PETSC_CHECK(PetscGlobalMinMaxReal(
            PetscObjectComm(reinterpret_cast<PetscObject>(model_->dm())),
            local_range, global_range));
        return global_range[1] > 0.0;
    }

    /// Configures the KSP: DM, default direct LU, options database, petsc::ignore_dm.
    ///
    /// The DM is that of the model and the direct LU is the linear part of the default
    /// solver profile.
    ///
    /// Because KSPSetFromOptions comes after the profile, -ksp_type, -pc_type and the KSP
    /// tolerances of the options database replace the direct LU. The constructor calls it.
    void setup_ksp(){
        FALL_N_PETSC_CHECK(KSPSetDM(solver_.get(), model_->dm()));
        // Direct LU by default, the linear part of the default nonlinear solver profile.
        // KSPSetFromOptions comes after it, so -ksp_type, -pc_type and the tolerances in
        // the options database still win.
        fall_n::apply_linear_solver_profile(
            solver_.get(), fall_n::canonical_default_nonlinear_solve_profiles().front());
        FALL_N_PETSC_CHECK(KSPSetFromOptions(solver_.get()));
        FALL_N_PETSC_CHECK(petsc::ignore_dm(solver_.get()));
    }

    /// Copies the solution into the model, adding the prescribed values.
    ///
    /// The displacement of the model becomes u_f scattered to the local vector plus the
    /// prescribed values.
    ///
    /// It commits no material state and does not update the strains; solve() does the
    /// latter. The PETSc calls other than the scatter are not checked.
    void sync_model(){
        VecSet(model_->displacement(), 0.0);
        FALL_N_PETSC_CHECK(DMGlobalToLocal(model_->dm(), u_.get(), INSERT_VALUES, model_->displacement()));
        VecAXPY        (model_->displacement(), 1.0, model_->prescribed());
    }

    /// Assembles and solves K u = f on the free degrees of freedom.
    ///
    /// Stages: fresh vectors and matrix, right-hand side (assemble_rhs), K from the elements
    /// (Model::add_K), optional -mat_view of K, KSP solve. On convergence the solution goes
    /// into the model (sync_model) and the strains of the material points are recomputed.
    ///
    /// \return true when the KSP converged; false when it reported divergence, and then the
    ///         model keeps the displacement and strains it had (see converged_reason())
    /// \throws petsc::Error when a checked PETSc call fails, or the exception that an element
    ///         raised during the assembly
    bool solve(){
        timer_.start("setup");
        create_vectors();
        create_matrix();
        assemble_rhs();
        timer_.stop("setup");

        timer_.start("assembly");
        model_->add_K(K_.get());
        timer_.stop("assembly");

        MatViewFromOptions(K_.get(), nullptr, "-mat_view");

        timer_.start("solve");
        FALL_N_PETSC_CHECK(KSPSetOperators(solver_.get(), K_.get(), K_.get()));
        FALL_N_PETSC_CHECK(KSPSolve(solver_.get(), f_.get(), u_.get()));
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(solver_.get(), &reason_));
        timer_.stop("solve");
        if (reason_ < 0) return false;

        timer_.start("commit");
        sync_model();
        model_->update_strains();
        timer_.stop("commit");
        return true;
    }

    /// Creates the KSP on PETSC_COMM_WORLD and configures it (setup_ksp).
    ///
    /// \param model  model to solve; not owned, must outlive the analysis and be set up
    ///               (Model::setup) before solve() (not checked)
    explicit LinearAnalysis(ModelT* model) : model_{model} {
        FALL_N_PETSC_CHECK(KSPCreate(PETSC_COMM_WORLD, solver_.ptr()));
        setup_ksp();
    }

    /// An analysis needs a model.
    LinearAnalysis() = delete;

    /// Releases the KSP, the matrix and the vectors.
    ~LinearAnalysis() = default;

    // Built in place from the model, like NonlinearAnalysis and DynamicAnalysis. No PETSc
    // context points into this object; the deleted operations keep the three analyses on
    // one ownership contract.
    LinearAnalysis(const LinearAnalysis&)            = delete;
    LinearAnalysis& operator=(const LinearAnalysis&) = delete;
    LinearAnalysis(LinearAnalysis&&)                 = delete;
    LinearAnalysis& operator=(LinearAnalysis&&)      = delete;
};

} // namespace fall_n
