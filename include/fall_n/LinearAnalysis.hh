// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::LinearAnalysis, the linear static analysis: it assembles the stiffness K and the
/// load vector of a Model on the free degrees of freedom and solves K u = f with a PETSc KSP,
/// by default a direct LU factorization [PETScUsersManual2026],
/// [bathe2014_FiniteElementProcedures].

#include <cstddef>
#include <memory>
#include <utility>
#include <petscksp.h>

#include <fall_n/Model.hh>
#include <fall_n/petsc/ksp.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/util/Timer.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/multigrid.hh>
#include <fall_n/solve/Steppable.hh>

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
/// holds only the prescribed values, scattered to the free degrees of freedom. The analysis
/// takes it from the residual of the problem at u = 0, r(0) = f_int(u_c) − f_ext, which is
/// also how NonlinearAnalysis starts. For the linear elements this analysis is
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
/// values. A converged solve commits its solution in the model (Model::commit): the field u_f
/// plus the prescribed values becomes Model::displacement(), and the elements commit their
/// history at it, which does nothing for a law without memory. With
/// solve::CommitRule::manual the solution stays as the trial displacement of the model
/// (Model::trial_displacement) and commit() accepts it later, which saves the commit of a
/// solution that the program only reads.
///
/// The analysis is built in place from a reference to the model, keeps its address, and is
/// neither default-constructible, copyable nor movable. The model must outlive it (not
/// checked). The template argument deduces from the model:
///
/// \code
/// LinearAnalysis analysis{model};  // LinearAnalysis<decltype(model)>
/// \endcode
///
/// \tparam ModelType  problem that the analysis solves: a Model, a solve::Problem, or any
///                    type with the capabilities of the requires clause
template <typename ModelType>
    requires solve::ResidualAssembling<ModelType> && solve::StiffnessAssembling<ModelType> &&
             solve::HistoryCommitting<ModelType> && solve::LoadScalable<ModelType>
class LinearAnalysis {
    ModelType* model_;         ///< model being solved; not owned, never null
    petsc::OwnedKSP solver_{}; ///< linear solver, created by the constructor

    petsc::OwnedMat K_{}; ///< global stiffness K on the free degrees of freedom
    /// Solution u_f [L] and right-hand side f_f − K_fc u_c [F] on the free degrees of freedom.
    ///
    /// For frames, rotations are in [rad] and moments in [F·L].
    petsc::OwnedUnknowns u_{}, f_{};

    /// KSP convergence reason of the last solve; KSP_CONVERGED_ITERATING before the first.
    KSPConvergedReason reason_{KSP_CONVERGED_ITERATING};

    bool keep_{false};  ///< see keep_stiffness()
    bool ready_{false}; ///< true when the solver holds the stiffness of the model
    /// Who commits a converged solution in the model, see set_commit_rule().
    solve::CommitRule commit_rule_{solve::CommitRule::automatic};

    /// Wall-clock time of the stages "setup", "assembly", "solve" and "commit" of solve().
    util::Timer timer_;

public:
    /// Problem type that the analysis solves, ModelType.
    using model_type = ModelType;

    /// Timer with the wall-clock time of the stages of solve().
    const util::Timer& timer() const { return timer_; }
    /// Timer with the wall-clock time of the stages of solve(), writable.
    util::Timer& timer() { return timer_; }

    /// Model that the analysis solves.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// Model that the analysis solves, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// Solution u of the last solve, a vector of unknowns; null before the first. Valid until the
    /// next solve; the analysis keeps ownership.
    [[nodiscard]] petsc::Unknowns solution() const { return u_; }
    /// KSP reason of the last solve; KSP_CONVERGED_ITERATING before the first.
    [[nodiscard]] KSPConvergedReason converged_reason() const noexcept { return reason_; }

    /// Takes the vectors u and f from the model (Model::make_vector), both zero.
    ///
    /// A stage of solve(), which builds its system afresh: the vectors of the previous solve
    /// are released as these replace them.
    void create_vectors()
    {
        u_ = model_->make_vector();
        f_ = model_->make_vector();
    }

    /// Takes the matrix K from the model (Model::make_matrix).
    ///
    /// A stage of solve(); the matrix of the previous solve is released as this one replaces
    /// it. The matrix accepts nonzeros outside its preallocation.
    void create_matrix()
    {
        K_ = model_->make_matrix();
        solve::detail::prepare_multigrid(std::as_const(*model_), solver_.get(), K_.get());
    }

    /// Writes the right-hand side into f: minus the residual of the problem at zero unknowns.
    ///
    /// The residual at u = 0 is r(0) = f_int(u_c) − f_ext, with u_c the prescribed values of the
    /// problem and f_ext its external force, the actions in time at the time of the problem
    /// included. The right-hand side is f_ext − f_int(u_c) = −r(0), and for the linear elements
    /// this analysis is meant for f_int(u_c) is K_fc u_c.
    ///
    /// A problem that says that its load cases are its only action (load_driven) gives that
    /// force directly, and its elements are not evaluated.
    ///
    /// \pre create_vectors() has run, so u = 0 and f exist (not checked).
    void assemble_rhs()
    {
        if constexpr (solve::detail::LoadReporting<ModelType>) {
            if (std::as_const(*model_).load_driven()) {
                model_->external_force(f_);
                return;
            }
        }
        // f takes r(0), and then f = 0 − r(0): the subtraction from the zero vector u keeps an
        // entry without load at +0.
        model_->assemble_residual(u_, f_);
        FALL_N_PETSC_CHECK(VecAYPX(f_, -1.0, u_));
    }

    /// Configures the KSP: DM, default direct LU, options database, petsc::ignore_dm.
    ///
    /// The DM is that of the model and the direct LU is the linear part of the default
    /// solver profile.
    ///
    /// Because KSPSetFromOptions comes after the profile, -ksp_type, -pc_type and the KSP
    /// tolerances of the options database replace the direct LU. The constructor calls it.
    void setup_solver()
    {
        const DM dm = solve::detail::dm_of(std::as_const(*model_));
        if (dm != nullptr) {
            FALL_N_PETSC_CHECK(KSPSetDM(solver_.get(), dm));
        }
        // Direct LU by default, the linear part of the default nonlinear solver profile.
        // KSPSetFromOptions comes after it, so -ksp_type, -pc_type and the tolerances in
        // the options database still win.
        solve::Profile::defaults().front().write(solver_.get());
        FALL_N_PETSC_CHECK(KSPSetFromOptions(solver_.get()));
        if (dm != nullptr) {
            FALL_N_PETSC_CHECK(petsc::ignore_dm(solver_.get()));
        }
    }

    /// Chooses who commits a converged solution in the model.
    ///
    /// \param rule  solve::CommitRule::automatic (the default): solve() commits its solution,
    ///              so Model::displacement() shows it and the elements commit their history at
    ///              it. solve::CommitRule::manual: solve() leaves the solution as the trial
    ///              displacement of the model and the caller commits it with commit(), or
    ///              never does.
    void set_commit_rule(solve::CommitRule rule) noexcept { commit_rule_ = rule; }
    /// Who commits a converged solution in the model; see set_commit_rule.
    [[nodiscard]] solve::CommitRule commit_rule() const noexcept { return commit_rule_; }

    /// Keeps the stiffness and its factorization between solves.
    ///
    /// By default every solve assembles K and factorizes it. With `on` the next solve does, and
    /// the ones after it only form their right-hand side and substitute, so a list of load
    /// combinations costs one factorization. The linear stiffness of a model does not change
    /// after its setup unless the program edits an element or adds a term: call this again
    /// after that, which drops the stiffness that was kept.
    ///
    /// \param on  true to keep the stiffness of the next solve, false for the default
    void keep_stiffness(bool on)
    {
        keep_ = on;
        ready_ = false;
    }

    /// Commits the solution of the last solve in the model (Model::commit): its displacement
    /// and the history of the elements are accepted together. The commit of
    /// solve::CommitRule::manual.
    ///
    /// \pre solve() has run and converged (not checked)
    /// \throws petsc::Error when a PETSc call fails, or the exception of an element
    void commit() { model_->commit(u_); }

    /// Assembles and solves K u = f on the free degrees of freedom, under the whole load of the
    /// model: every load case at the load factor 1.
    ///
    /// \return true when the KSP converged; false when it reported divergence, and then the
    ///         model keeps the state it had (see converged_reason())
    /// \throws petsc::Error when a checked PETSc call fails, or the exception that an element
    ///         raised during the assembly
    bool solve()
    {
        prepare_problem();
        solve::detail::load_every_case(*model_, 1.0);
        return solve_system();
    }

    /// Assembles and solves K u = f under a load combination and nothing else: each of its
    /// cases at its coefficient, and every case that it does not name at the load factor 0.
    ///
    /// A linear solution has no path, so the load that an earlier solve left in the model does
    /// not enter this one, and one analysis solves a list of combinations one after another.
    ///
    /// \param combination  load cases of the model with their coefficients
    /// \return true when the KSP converged; false when it reported divergence, and then the
    ///         model keeps the state it had (see converged_reason())
    /// \throws fall_n::Error of kind usage when the combination names a load case that the
    ///         model does not have; petsc::Error when a checked PETSc call fails
    bool solve(const bc::LoadCombination& combination)
    {
        prepare_problem();
        solve::detail::load_every_case(*model_, 0.0);
        solve::detail::load_combination(*model_, combination, 1.0);
        return solve_system();
    }

    /// Sets the problem up, when it has a setup, and checks that a problem of erased type
    /// offers the capabilities of this analysis.
    ///
    /// \throws fall_n::Error of kind usage when a solve::Problem does not offer the linear
    ///         stiffness or the load factor
    void prepare_problem()
    {
        solve::detail::prepare(*model_);
        solve::detail::require_capabilities(
            *model_, "LinearAnalysis", {solve::Capability::stiffness, solve::Capability::load});
    }

    /// Assembles and solves K u = f at the trial load factors of the model.
    ///
    /// Stages: fresh vectors and matrix, right-hand side (assemble_rhs), K of the model
    /// (Model::assemble_K), optional -mat_view of K, KSP solve. On convergence the solution is
    /// committed in the model with its load factors, or left as its trial state with
    /// solve::CommitRule::manual. On divergence the trial state of the model is reverted.
    ///
    /// \pre the model is set up and its trial load factors are those of the solve (solve())
    /// \return true when the KSP converged
    bool solve_system()
    {
        timer_.start("setup");
        const bool kept = keep_ && ready_;
        create_vectors();
        if (!kept) {
            ready_ = false;
            create_matrix();
        }
        assemble_rhs();
        timer_.stop("setup");

        timer_.start("assembly");
        if (!kept) {
            model_->assemble_K(K_.get());
            FALL_N_PETSC_CHECK(MatViewFromOptions(K_.get(), nullptr, "-mat_view"));
            FALL_N_PETSC_CHECK(KSPSetOperators(solver_.get(), K_.get(), K_.get()));
            ready_ = true;
        }
        timer_.stop("assembly");

        // A KSP whose operator did not change keeps its factorization.
        timer_.start("solve");
        FALL_N_PETSC_CHECK(KSPSolve(solver_.get(), f_, u_));
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(solver_.get(), &reason_));
        timer_.stop("solve");
        if (reason_ < 0) {
            model_->revert();
            return false;
        }

        timer_.start("commit");
        if (commit_rule_ == solve::CommitRule::automatic) {
            model_->commit(u_);
        } else {
            model_->set_trial(u_);
        }
        timer_.stop("commit");
        return true;
    }

    /// Creates the KSP on the communicator of the model and configures it (setup_solver).
    ///
    /// \param model  model to solve; not owned, must outlive the analysis. solve() sets it up
    ///               (Model::setup) when its caller has not.
    explicit LinearAnalysis(ModelType& model) : model_{std::addressof(model)}
    {
        FALL_N_PETSC_CHECK(KSPCreate(solve::detail::comm_of(std::as_const(model)), solver_.ptr()));
        setup_solver();
    }

    /// An analysis needs a model.
    LinearAnalysis() = delete;

    /// Releases the KSP, the matrix and the vectors.
    ~LinearAnalysis() = default;

    // Built in place from the model, like NonlinearAnalysis and DynamicAnalysis. No PETSc
    // context points into this object; the deleted operations keep the analyses on one
    // ownership contract.
    LinearAnalysis(const LinearAnalysis&) = delete;
    LinearAnalysis& operator=(const LinearAnalysis&) = delete;
    LinearAnalysis(LinearAnalysis&&) = delete;
    LinearAnalysis& operator=(LinearAnalysis&&) = delete;
};

} // namespace fall_n
