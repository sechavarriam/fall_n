// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

/// \file
/// fall_n::ModalAnalysis, the natural frequencies and mode shapes of a discrete problem, with
/// their participation factors and effective masses. It needs SLEPc.
#pragma once

#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/eigenpairs.hh>

namespace fall_n {

namespace solve {

/// The stiffness of a modal analysis.
enum class Stiffness {
    /// The linear stiffness K of the virgin material at u = 0 (StiffnessAssembling), the
    /// default.
    initial,
    /// The tangent stiffness K_T at the accepted state of the problem (TangentAssembling).
    tangent
};

} // namespace solve

/// Modal analysis of a discrete problem: the modes of K φ = ω² M φ of lowest frequency
/// [bathe2014_FiniteElementProcedures].
///
/// solve(n) assembles the stiffness and the mass of the problem and finds n modes with the
/// Krylov-Schur method of SLEPc [HernandezRomanVidal2005_SLEPc], in ascending order of |ω²|. Each shape φ_k is a
/// vector of unknowns with φ_kᵀ M φ_k = 1 and its entry of largest magnitude positive, and
/// the shapes are orthogonal in M and in K. The accessors take the number of the mode, from 0.
///
/// The stiffness is by default the initial one, K, that of the unloaded structure with its
/// virgin material. With solve::Stiffness::tangent it is K_T at the state that the problem has
/// accepted, so a structure is analyzed after a preload or after damage. K_T must be
/// symmetric: solve() rejects a tangent that is not, such as the one of a law with a
/// non-associated flow. Past a limit point K_T has a negative eigenvalue: eigenvalue(k) is then
/// negative and the state is unstable in the shape of that mode.
///
/// The participation factor of mode k for the base motion along a global axis is
/// Γ_k = φ_kᵀ M ĝ, with ĝ the unit rigid translation along the axis, its effective mass Γ_k²,
/// and total_mass(axis) = ĝᵀ M ĝ, which the effective masses of all the modes add up to. They
/// exist for a problem that gives its rigid translations (solve::RigidMoving).
///
/// The options of SLEPc and of its inner solver take the prefix `modal_`. A structure without
/// supports has a singular K, which the default shift ω² = 0 cannot factorize:
/// `-modal_eps_target` with a small negative value moves the shift, and the rigid modes appear
/// with ω² = 0.
///
/// The analysis keeps the address of the problem, which must outlive it, and does not change
/// its state.
///
/// \code
/// fall_n::ModalAnalysis modal{model};
/// if (modal.solve(6)) {
///     const double T_1 = modal.period(0);
///     const double share = modal.effective_mass(0, 0) / modal.total_mass(0);
/// }
/// \endcode
///
/// \tparam ModelType  problem to analyze: a Model, a solve::Problem, or any type with the
///                    capabilities of the requires clause
template <typename ModelType>
    requires solve::StiffnessAssembling<ModelType> && solve::MassAssembling<ModelType>
class ModalAnalysis {
    /// The product M ĝ and the mass ĝᵀ M ĝ of one axis.
    struct Translation {
        std::size_t axis{0};            ///< global axis
        petsc::OwnedUnknowns inertia{}; ///< M ĝ [M]
        double mass{0.0};               ///< ĝᵀ M ĝ [M]
    };

    ModelType* model_; ///< problem being analyzed; not owned, never null
    solve::Stiffness stiffness_{solve::Stiffness::initial}; ///< see set_stiffness
    petsc::OwnedMat M_{};                                   ///< mass matrix of the last solve
    solve::detail::Eigenpairs modes_;                       ///< ω² and φ of the last solve
    mutable std::vector<Translation> translations_{};       ///< axes asked for since the last solve

    /// Throws the usage error of a mode that the last solve did not find.
    void require_mode(std::string_view call, int k) const
    {
        if (k < 0 || k >= num_modes()) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::ModalAnalysis::{}: mode {} asked for, and the last "
                                    "solve found {}",
                                    call, k, num_modes())};
        }
    }

    /// The tangent stiffness at the accepted state, with the trial state discarded afterwards.
    void assemble_tangent(Mat K)
    {
        if constexpr (solve::TangentAssembling<ModelType> && solve::HistoryCommitting<ModelType>) {
            const petsc::OwnedUnknowns u = model_->make_vector();
            std::as_const(*model_).unknowns(u);
            model_->assemble_K_T(u, K);
            model_->revert();
        } else {
            throw Error{ErrorKind::usage,
                        "fall_n::ModalAnalysis::solve: the problem has no tangent stiffness at an "
                        "accepted state"};
        }
    }

    /// Throws a usage error when ‖K − Kᵀ‖ exceeds 10⁻⁸ ‖K‖ in the Frobenius norm.
    static void require_symmetric(Mat K)
    {
        petsc::OwnedMat gap;
        PetscReal size = 0.0;
        PetscReal apart = 0.0;
        FALL_N_PETSC_CHECK(MatNorm(K, NORM_FROBENIUS, &size));
        FALL_N_PETSC_CHECK(MatTranspose(K, MAT_INITIAL_MATRIX, gap.ptr()));
        FALL_N_PETSC_CHECK(MatAXPY(gap.get(), -1.0, K, DIFFERENT_NONZERO_PATTERN));
        FALL_N_PETSC_CHECK(MatNorm(gap.get(), NORM_FROBENIUS, &apart));
        if (apart > 1.0e-8 * size) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::ModalAnalysis::solve: the stiffness is not symmetric "
                                    "(relative difference {:.2e}), and its modes are not those "
                                    "of a symmetric problem",
                                    static_cast<double>(apart / size))};
        }
    }

    /// M ĝ and ĝᵀ M ĝ of an axis, built at the first call after a solve.
    const Translation& translation(std::size_t axis) const
        requires solve::RigidMoving<ModelType>
    {
        for (const auto& known : translations_) {
            if (known.axis == axis) {
                return known;
            }
        }
        if (!M_) {
            throw Error{ErrorKind::usage,
                        "fall_n::ModalAnalysis: solve() must run before the masses are read"};
        }
        Vec g = nullptr;
        Vec inertia = nullptr;
        FALL_N_PETSC_CHECK(MatCreateVecs(M_.get(), &g, &inertia));
        const petsc::OwnedUnknowns direction{g};
        Translation made{.axis = axis, .inertia = petsc::OwnedUnknowns{inertia}};
        std::as_const(*model_).rigid_translation(axis, direction);
        FALL_N_PETSC_CHECK(MatMult(M_.get(), direction, made.inertia));
        PetscScalar mass = 0.0;
        FALL_N_PETSC_CHECK(VecDot(made.inertia, direction, &mass));
        made.mass = static_cast<double>(mass);
        return translations_.emplace_back(std::move(made));
    }

public:
    /// Problem type that the analysis takes, ModelType.
    using model_type = ModelType;

    /// Keeps the address of the problem; nothing is assembled until solve().
    ///
    /// \param model  problem to analyze; not owned, it must outlive the analysis
    explicit ModalAnalysis(ModelType& model) : model_{std::addressof(model)} {}

    /// An analysis needs a problem.
    ModalAnalysis() = delete;
    /// Releases the mass matrix and the shapes.
    ~ModalAnalysis() = default;
    // Built in place from the problem, like the other analyses.
    ModalAnalysis(const ModalAnalysis&) = delete;
    ModalAnalysis& operator=(const ModalAnalysis&) = delete;
    ModalAnalysis(ModalAnalysis&&) = delete;
    ModalAnalysis& operator=(ModalAnalysis&&) = delete;

    /// The problem that the analysis takes.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// The problem that the analysis takes, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// Chooses the stiffness of the next solve; the initial one by default.
    void set_stiffness(solve::Stiffness which) noexcept { stiffness_ = which; }
    /// The stiffness that solve() takes.
    [[nodiscard]] solve::Stiffness stiffness() const noexcept { return stiffness_; }

    /// Finds the count modes of lowest frequency and replaces the ones of the last solve.
    ///
    /// A direction without mass has no mode, so there are no more modes than masses. When a
    /// mass matrix that is not diagonal has fewer, as that of a rule with one point by cell,
    /// asking for more may end in a petsc::Error.
    ///
    /// \param count  number of modes, positive
    /// \return true when all of them converged; num_modes() says how many did
    /// \throws fall_n::Error of kind usage when count is not positive, when the problem has no
    ///         mass, when the tangent stiffness was asked for and the problem has none or it is
    ///         not symmetric, or when a problem of erased type lacks the stiffness or the mass;
    ///         petsc::Error when the stiffness is singular, as without supports
    bool solve(int count)
    {
        if (count < 1) {
            throw Error{ErrorKind::usage,
                        "fall_n::ModalAnalysis::solve: the number of modes must be positive"};
        }
        solve::detail::prepare(*model_);
        solve::detail::require_capabilities(
            *model_, "ModalAnalysis", {solve::Capability::stiffness, solve::Capability::mass});
        modes_ = {};
        translations_.clear();

        const petsc::OwnedMat K = std::as_const(*model_).make_matrix();
        if (stiffness_ == solve::Stiffness::tangent) {
            assemble_tangent(K);
        } else {
            model_->assemble_K(K);
        }
        require_symmetric(K);

        M_ = std::as_const(*model_).make_matrix();
        model_->assemble_M(M_);
        PetscReal mass = 0.0;
        FALL_N_PETSC_CHECK(MatNorm(M_.get(), NORM_FROBENIUS, &mass));
        if (!(mass > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::ModalAnalysis::solve: the mass matrix is zero; set the density"};
        }

        modes_ = solve::detail::smallest_eigenpairs(K.get(), M_.get(), count, "modal_");
        return modes_.converged;
    }

    /// Number of modes that the last solve found.
    [[nodiscard]] int num_modes() const noexcept { return static_cast<int>(modes_.values.size()); }

    /// Eigenvalue ω_k² of mode k [rad²/T²]; negative for a mode in which the state is unstable.
    ///
    /// \throws fall_n::Error of kind usage when the last solve did not find mode k, as the
    ///         other accessors of a mode
    [[nodiscard]] double eigenvalue(int k) const
    {
        require_mode("eigenvalue", k);
        return modes_.values[static_cast<std::size_t>(k)];
    }
    /// Angular frequency ω_k [rad/T]; NaN when ω_k² is negative.
    [[nodiscard]] double angular_frequency(int k) const
    {
        const double value = eigenvalue(k);
        return value < 0.0 ? std::numeric_limits<double>::quiet_NaN() : std::sqrt(value);
    }
    /// Frequency f_k = ω_k / 2π [1/T].
    [[nodiscard]] double frequency(int k) const
    {
        return angular_frequency(k) / (2.0 * std::numbers::pi);
    }
    /// Period T_k = 2π / ω_k [T]; infinite for a rigid mode.
    [[nodiscard]] double period(int k) const
    {
        return 2.0 * std::numbers::pi / angular_frequency(k);
    }
    /// Shape φ_k, a vector of unknowns with φ_kᵀ M φ_k = 1. Valid until the next solve; the
    /// analysis keeps ownership.
    [[nodiscard]] petsc::Unknowns shape(int k) const
    {
        require_mode("shape", k);
        return modes_.vectors[static_cast<std::size_t>(k)];
    }

    /// Participation factor Γ_k = φ_kᵀ M ĝ of mode k for the base motion along an axis [√M].
    ///
    /// \param k     number of the mode, from 0
    /// \param axis  global axis of the motion, 0 to dim − 1
    [[nodiscard]] double participation_factor(int k, std::size_t axis) const
        requires solve::RigidMoving<ModelType>
    {
        PetscScalar factor = 0.0;
        FALL_N_PETSC_CHECK(VecDot(shape(k), translation(axis).inertia, &factor));
        return static_cast<double>(factor);
    }
    /// Effective mass Γ_k² of mode k along an axis [M].
    [[nodiscard]] double effective_mass(int k, std::size_t axis) const
        requires solve::RigidMoving<ModelType>
    {
        const double factor = participation_factor(k, axis);
        return factor * factor;
    }
    /// Mass ĝᵀ M ĝ that the unknowns carry along an axis [M]: the sum of the effective masses
    /// of all the modes. The mass of the supports is not in it.
    [[nodiscard]] double total_mass(std::size_t axis) const
        requires solve::RigidMoving<ModelType>
    {
        return translation(axis).mass;
    }
};

} // namespace fall_n
