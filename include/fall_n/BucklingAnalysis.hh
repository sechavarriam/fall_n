// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

/// \file
/// fall_n::BucklingAnalysis, the linearized buckling loads and shapes of a discrete problem. It
/// needs SLEPc.
#pragma once

#include <cstddef>
#include <format>
#include <memory>
#include <string_view>
#include <utility>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/eigenpairs.hh>

namespace fall_n {

namespace solve {

/// Where a buckling analysis takes the geometric stiffness from.
enum class GeometricStiffness {
    /// The elements give it, from the linear stress of the reference load on the reference
    /// configuration (GeometricAssembling), the default.
    element,
    /// The difference K_T(u) − K_T(0) of the tangent stiffness at the linear solution u and at
    /// zero (TangentAssembling).
    difference
};

} // namespace solve

/// Linearized buckling analysis of a discrete problem: the load factors λ and the shapes φ of
/// (K + λ K_σ) φ = 0 [bathe2014_FiniteElementProcedures].
///
/// solve(n, combination) solves K u = f under a load combination, assembles the geometric
/// stiffness K_σ of the stress of u, and finds the n smallest positive factors λ: the
/// combination multiplied by critical_factor(0) makes the structure lose its stability in
/// shape(0). A load whose reverse buckles the structure, and not the load itself, has no
/// positive factor, and the analysis finds none. The accepted state of the problem does not
/// change.
///
/// K is the linear stiffness of the virgin material on the reference configuration, so the
/// factors are those of an elastic structure that hardly deforms before it buckles. An
/// imperfect or yielding structure fails below them, and a NonlinearAnalysis with nonlinear
/// kinematics follows it.
///
/// K_σ comes from the elements, by the linear stress on the reference configuration, so the
/// factors scale with the inverse of the load exactly, for elements of linear and of nonlinear
/// kinematics alike. With solve::GeometricStiffness::difference it is K_T(u) − K_T(0), which
/// any problem with a tangent stiffness gives and which needs elements with nonlinear
/// kinematics. That difference also holds the stiffness of the initial displacements and the
/// change of the material. For a small reference load its factors differ from those of the
/// first form by the order of the strain at buckling, whatever the load, and a large one adds
/// the terms of higher order. With kin::shell::Corotational the difference carries a membrane
/// stiffness without a sign, and the factors are wrong.
///
/// The problem solved is −K_σ φ = μ K φ with μ = 1/λ, whose right side is positive definite,
/// for the largest μ, by the Krylov-Schur method of SLEPc [HernandezRomanVidal2005_SLEPc]. Its
/// options take the prefix `buckling_`. Each shape is scaled to a largest entry of 1.
///
/// The analysis keeps the address of the problem, which must outlive it.
///
/// \code
/// fall_n::BucklingAnalysis buckling{model};
/// if (buckling.solve(3, fall_n::bc::LoadCombination{{"dead", 1.2}, {"live", 1.6}})) {
///     const double lambda = buckling.critical_factor(0);
/// }
/// \endcode
///
/// \tparam ModelType  problem to analyze: a Model, a solve::Problem, or any type with the
///                    capabilities of the requires clause
template <typename ModelType>
    requires solve::ResidualAssembling<ModelType> && solve::StiffnessAssembling<ModelType> &&
             solve::HistoryCommitting<ModelType> && solve::LoadScalable<ModelType> &&
             (solve::GeometricAssembling<ModelType> || solve::TangentAssembling<ModelType>)
class BucklingAnalysis {
    ModelType* model_; ///< problem being analyzed; not owned, never null
    solve::GeometricStiffness source_{solve::GeometricStiffness::element}; ///< source of K_σ
    solve::detail::Eigenpairs modes_; ///< λ and φ of the last solve

    /// Throws the usage error of a mode that the last solve did not find.
    void require_mode(std::string_view call, int k) const
    {
        if (k < 0 || k >= num_modes()) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::BucklingAnalysis::{}: mode {} asked for, and the last "
                                    "solve found {}",
                                    call, k, num_modes())};
        }
    }

    /// Writes A = −K_σ at the linear solution u into K_g.
    void assemble_negative(petsc::Unknowns u, Mat K_g)
    {
        if (source_ == solve::GeometricStiffness::element) {
            if constexpr (solve::GeometricAssembling<ModelType>) {
                solve::detail::require_capabilities(*model_, "BucklingAnalysis",
                                                    {solve::Capability::geometric});
                model_->assemble_K_sigma(u, K_g);
            } else {
                throw Error{ErrorKind::usage,
                            "fall_n::BucklingAnalysis::solve: the problem gives no geometric "
                            "stiffness; set_geometric_stiffness(solve::GeometricStiffness::"
                            "difference) takes it from the tangent"};
            }
        } else {
            if constexpr (solve::TangentAssembling<ModelType>) {
                const petsc::OwnedMat K_0 = std::as_const(*model_).make_matrix();
                const petsc::OwnedUnknowns zero = std::as_const(*model_).make_vector();
                model_->assemble_K_T(zero, K_0);
                model_->assemble_K_T(u, K_g);
                FALL_N_PETSC_CHECK(MatAXPY(K_g, -1.0, K_0.get(), UNKNOWN_NONZERO_PATTERN));
            } else {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::BucklingAnalysis::solve: the problem has no tangent stiffness"};
            }
        }
        FALL_N_PETSC_CHECK(MatScale(K_g, -1.0));
    }

    /// Finds the modes once `linear` has solved the reference load.
    bool solve_modes(LinearAnalysis<ModelType>& linear, int count)
    {
        const petsc::OwnedMat K_g = std::as_const(*model_).make_matrix();
        assemble_negative(linear.solution(), K_g);
        model_->revert();
        PetscReal size = 0.0;
        FALL_N_PETSC_CHECK(MatNorm(K_g.get(), NORM_FROBENIUS, &size));
        if (!(size > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::BucklingAnalysis::solve: the reference load gives no geometric "
                        "stiffness; the loads are zero, or the kinematics of the elements is "
                        "linear and the difference of tangents was asked for"};
        }
        const petsc::OwnedMat K = std::as_const(*model_).make_matrix();
        model_->assemble_K(K);
        modes_ = solve::detail::critical_eigenpairs(K_g.get(), K.get(), count, "buckling_");
        return modes_.converged;
    }

    /// Checks the arguments, prepares the problem and forgets the last modes.
    void begin(int count)
    {
        if (count < 1) {
            throw Error{ErrorKind::usage,
                        "fall_n::BucklingAnalysis::solve: the number of modes must be positive"};
        }
        modes_ = {};
        solve::detail::prepare(*model_);
    }

public:
    /// Problem type that the analysis takes, ModelType.
    using model_type = ModelType;

    /// Keeps the address of the problem; nothing is assembled until solve().
    ///
    /// \param model  problem to analyze; not owned, it must outlive the analysis
    explicit BucklingAnalysis(ModelType& model) : model_{std::addressof(model)} {}

    /// An analysis needs a problem.
    BucklingAnalysis() = delete;
    /// Releases the shapes.
    ~BucklingAnalysis() = default;
    // Built in place from the problem, like the other analyses.
    BucklingAnalysis(const BucklingAnalysis&) = delete;
    BucklingAnalysis& operator=(const BucklingAnalysis&) = delete;
    BucklingAnalysis(BucklingAnalysis&&) = delete;
    BucklingAnalysis& operator=(BucklingAnalysis&&) = delete;

    /// The problem that the analysis takes.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// The problem that the analysis takes, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// Chooses where the next solve takes K_σ from; the elements by default.
    void set_geometric_stiffness(solve::GeometricStiffness source) noexcept { source_ = source; }
    /// Where solve() takes K_σ from.
    [[nodiscard]] solve::GeometricStiffness geometric_stiffness() const noexcept { return source_; }

    /// Finds the count smallest load factors of a load combination, taken alone, and replaces
    /// the modes of the last solve.
    ///
    /// Under a load that only pulls there is no mode to converge to, and SLEPc iterates to its
    /// limit before it gives up, which grows with the model. `-buckling_eps_max_it` lowers it.
    ///
    /// \param count        number of modes, positive
    /// \param combination  load cases with their coefficients: the reference load
    /// \return true when all of them were found; num_modes() says how many were, and there may
    ///         be fewer than count that are positive
    /// \throws fall_n::Error of kind usage when count is not positive, when the combination
    ///         names a load case that the problem does not have, when the load gives no
    ///         geometric stiffness, or when the problem cannot give it from the chosen source;
    ///         petsc::Error when K is singular
    bool solve(int count, const bc::LoadCombination& combination)
    {
        begin(count);
        LinearAnalysis<ModelType> linear{*model_};
        linear.set_commit_rule(solve::CommitRule::manual);
        return linear.solve(combination) && solve_modes(linear, count);
    }

    /// Finds the count smallest load factors of the whole load of the problem, every load case
    /// at the factor 1. See solve(int, const bc::LoadCombination&).
    bool solve(int count)
    {
        begin(count);
        LinearAnalysis<ModelType> linear{*model_};
        linear.set_commit_rule(solve::CommitRule::manual);
        return linear.solve() && solve_modes(linear, count);
    }

    /// Number of modes that the last solve found.
    [[nodiscard]] int num_modes() const noexcept { return static_cast<int>(modes_.values.size()); }

    /// Factor λ_k > 0 that takes the reference load to the buckling in mode k [-], ascending
    /// with k from 0.
    ///
    /// \throws fall_n::Error of kind usage when the last solve did not find mode k
    [[nodiscard]] double critical_factor(int k) const
    {
        require_mode("critical_factor", k);
        return modes_.values[static_cast<std::size_t>(k)];
    }
    /// Shape φ_k, a vector of unknowns with its largest entry equal to 1. Valid until the next
    /// solve; the analysis keeps ownership.
    ///
    /// \throws fall_n::Error of kind usage when the last solve did not find mode k
    [[nodiscard]] petsc::Unknowns shape(int k) const
    {
        require_mode("shape", k);
        return modes_.vectors[static_cast<std::size_t>(k)];
    }
};

} // namespace fall_n
