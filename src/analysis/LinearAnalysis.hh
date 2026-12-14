#ifndef FALL_N_SRC_ANALYSIS_LINEARANALYSIS_HH
#define FALL_N_SRC_ANALYSIS_LINEARANALYSIS_HH

#include <cstddef>
#include <petscksp.h>

#include "../model/Model.hh"
#include "../petsc/KspCompatibility.hh"
#include "../petsc/PetscRaii.hh"
#include "../utils/Benchmark.hh"
#include "AnalysisRouteAudit.hh"
#include "NonlinearSolvePolicy.hh"

// =============================================================================
//  LinearAnalysis — PETSc KSP-driven linear static solver
// =============================================================================
//
//  Solves the linear system  K u = f  using PETSc's KSP interface.
//
//  Prescribed values. The PetscSection removes constrained DOFs from the
//  global vector, so the unknowns are the free DOFs u_f and the solve is
//
//      K_ff u_f = f_f - K_fc u_c .
//
//  The term K_fc u_c is formed as NonlinearAnalysis forms its residual at
//  u = 0: the element internal forces of the local imposed field, scattered
//  to the free DOFs. For the linear elements this analysis targets, the
//  internal force of a field is K_e times that field. The committed state is
//  u_f plus the imposed field.
//
//  Linear solver. The KSP starts from the direct LU of the canonical
//  nonlinear solve profile; the PETSc options database (-ksp_type, -pc_type,
//  tolerances) still overrides it. solve() returns false when the KSP
//  reports divergence, and then leaves the model state as it was.
//
//  Template parameters mirror NonlinearAnalysis for consistency:
//    - MaterialPolicy   : material model (dim, StrainT, StressT)
//    - KinematicPolicy  : strain measure (SmallStrain default)
//    - ndofs            : DOFs per node (default: dim)
//    - ElemPolicy       : element storage policy (Single/Multi)
//
// =============================================================================

namespace fall_n {

template <typename MaterialPolicy,
          typename KinematicPolicy = continuum::SmallStrain,
          std::size_t ndofs = MaterialPolicy::dim,
          typename ElemPolicy = SingleElementPolicy<ContinuumElement<MaterialPolicy, ndofs, KinematicPolicy>>>
class LinearAnalysis
{
    using ModelT = Model<MaterialPolicy, KinematicPolicy, ndofs, ElemPolicy>;
    static constexpr auto dim = MaterialPolicy::dim;

    ModelT* model_{nullptr};
    petsc::OwnedKSP solver_{};

    petsc::OwnedMat K{};
    petsc::OwnedVec U{}, F{};

    KSPConvergedReason reason_{KSP_CONVERGED_ITERATING};

    util::AnalysisTimer timer_;

public:
    using model_type = ModelT;
    using element_type = typename ModelT::element_type;
    using analysis_route_tag =
        fall_n::AnalysisRouteTag<fall_n::AnalysisRouteKind::linear_static>;
    static constexpr fall_n::AnalysisRouteKind analysis_route_kind =
        fall_n::AnalysisRouteKind::linear_static;
    static constexpr fall_n::AnalysisRouteAuditScope analysis_route_audit_scope =
        fall_n::canonical_analysis_route_audit_scope(analysis_route_kind);

    /// Access the performance timer.
    const util::AnalysisTimer& timer() const { return timer_; }
          util::AnalysisTimer& timer()       { return timer_; }

    auto get_model() const { return model_; }

    /// KSP reason of the last solve; KSP_CONVERGED_ITERATING before the first.
    [[nodiscard]] KSPConvergedReason converged_reason() const noexcept { return reason_; }

    // Each solve builds its system afresh; reset() releases the objects of
    // the previous solve before PETSc writes the new handles.
    void setup_vector_sizes(){
        U.reset();
        F.reset();
        FALL_N_PETSC_CHECK(DMCreateGlobalVector(model_->get_plex(), U.ptr()));
        FALL_N_PETSC_CHECK(VecDuplicate(U.get(), F.ptr()));
        FALL_N_PETSC_CHECK(VecSet(U.get(), 0.0));
        FALL_N_PETSC_CHECK(VecSet(F.get(), 0.0));
    }

    void setup_matrix_sizes(){
        K.reset();
        FALL_N_PETSC_CHECK(DMCreateMatrix(model_->get_plex(), K.ptr()));
        FALL_N_PETSC_CHECK(MatSetOption(K.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        FALL_N_PETSC_CHECK(MatZeroEntries(K.get()));
    }

    // F = f_ext - f_int(u_D) on the free DOFs, u_D being the imposed field.
    void set_RHS(){
        DM dm = model_->get_plex();
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, model_->force_vector(), ADD_VALUES, F.get()));

        if (!has_imposed_values()) return;

        // Same assembly as the nonlinear residual at U = 0, where the local
        // field is the imposed one: element internal forces into a local
        // vector, then a scatter that keeps only the free DOFs.
        Vec f_int_local;
        FALL_N_PETSC_CHECK(DMGetLocalVector(dm, &f_int_local));
        FALL_N_PETSC_CHECK(VecSet(f_int_local, 0.0));
        for (auto& element : model_->elements()) {
            element.compute_internal_forces(model_->imposed_solution(), f_int_local);
        }

        Vec f_int;
        FALL_N_PETSC_CHECK(DMGetGlobalVector(dm, &f_int));
        FALL_N_PETSC_CHECK(VecSet(f_int, 0.0));
        FALL_N_PETSC_CHECK(DMLocalToGlobal(dm, f_int_local, ADD_VALUES, f_int));
        FALL_N_PETSC_CHECK(VecAXPY(F.get(), -1.0, f_int));

        FALL_N_PETSC_CHECK(DMRestoreGlobalVector(dm, &f_int));
        FALL_N_PETSC_CHECK(DMRestoreLocalVector(dm, &f_int_local));
    }

    // True when any rank holds a non-zero imposed value. The reduction keeps
    // every rank on the same branch of set_RHS(), whose scatter is collective.
    // Without imposed values the right-hand side is the nodal load alone.
    [[nodiscard]] bool has_imposed_values(){
        PetscReal local_max = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(model_->imposed_solution(), NORM_INFINITY, &local_max));
        const PetscReal local_range[2] = {local_max, local_max};
        PetscReal global_range[2] = {0.0, 0.0};
        FALL_N_PETSC_CHECK(PetscGlobalMinMaxReal(
            PetscObjectComm(reinterpret_cast<PetscObject>(model_->get_plex())),
            local_range, global_range));
        return global_range[1] > 0.0;
    }

    void setup_solver(){
        FALL_N_PETSC_CHECK(KSPSetDM(solver_.get(), model_->get_plex()));
        // Direct LU by default, the linear part of the canonical nonlinear
        // solve profile. KSPSetFromOptions comes after it, so -ksp_type,
        // -pc_type and the tolerances in the options database still win.
        fall_n::apply_linear_solver_profile(
            solver_.get(), fall_n::canonical_default_nonlinear_solve_profiles().front());
        FALL_N_PETSC_CHECK(KSPSetFromOptions(solver_.get()));
        FALL_N_PETSC_CHECK(petsc::disable_dm_activity_for_manual_linear_solve(solver_.get()));
    }

    void commit_model_state(){
        VecSet(model_->state_vector(), 0.0);
        FALL_N_PETSC_CHECK(DMGlobalToLocal(model_->get_plex(), U.get(), INSERT_VALUES, model_->state_vector()));
        VecAXPY        (model_->state_vector(), 1.0, model_->imposed_solution());
    }

    /// Assembles and solves K u = f. Returns true and commits the model state
    /// when the KSP converges; returns false and leaves the state untouched
    /// otherwise (see converged_reason()).
    bool solve(){
        timer_.start("setup");
        setup_vector_sizes();
        setup_matrix_sizes();
        set_RHS();
        timer_.stop("setup");

        timer_.start("assembly");
        model_->inject_K(K.get());
        timer_.stop("assembly");

        MatViewFromOptions(K.get(), nullptr, "-mat_view");

        timer_.start("solve");
        FALL_N_PETSC_CHECK(KSPSetOperators(solver_.get(), K.get(), K.get()));
        FALL_N_PETSC_CHECK(KSPSolve(solver_.get(), F.get(), U.get()));
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(solver_.get(), &reason_));
        timer_.stop("solve");
        if (reason_ < 0) return false;

        timer_.start("commit");
        commit_model_state();
        model_->update_elements_state();
        timer_.stop("commit");
        return true;
    }

    explicit LinearAnalysis(ModelT* model) : model_{model} {
        FALL_N_PETSC_CHECK(KSPCreate(PETSC_COMM_WORLD, solver_.ptr()));
        setup_solver();
    }

    LinearAnalysis() = delete;

    ~LinearAnalysis() = default;

    // Built in place from the model, like NonlinearAnalysis and
    // DynamicAnalysis.  No PETSc context points into this object today; the
    // deleted operations keep the three analyses on one ownership contract.
    LinearAnalysis(const LinearAnalysis&)            = delete;
    LinearAnalysis& operator=(const LinearAnalysis&) = delete;
    LinearAnalysis(LinearAnalysis&&)                 = delete;
    LinearAnalysis& operator=(LinearAnalysis&&)      = delete;
};

} // namespace fall_n

#endif // FALL_N_SRC_ANALYSIS_LINEARANALYSIS_HH
