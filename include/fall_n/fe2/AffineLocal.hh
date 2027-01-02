// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::AffineLocal, an analytic local model of a two-scale site whose section law is affine,
/// S(e) = b + D e, and its step result fe2::AffineReport. It follows the local-model protocol
/// (drive, solve, commit, revert, checkpoint) without a continuum solve, so the coupling
/// algorithms can be exercised and checked against a known operator. FE² after
/// [FeyelChaboche2000_FE2].

#include <cstddef>
#include <string_view>

#include <Eigen/Dense>

#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/fe2/Executor.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n::fe2 {

/// Result of one step of an AffineLocal.
struct AffineReport {
    /// Always true: the affine law has no iterations that could fail.
    bool converged{true};
};

/// Local model with the affine section law S(e) = b + D e.
///
/// The generalized strain e = [ε₀, κ_y, κ_z, γ_y, γ_z, θ_x′] is the mean of the strains of the
/// two end faces of the drive, e = ½ (e_A + e_B); D is a constant 6×6 section tangent and b a
/// constant resultant vector [N, M_y, M_z, V_y, V_z, T]. The model keeps a trial and a committed
/// response with the transactional semantics of the other local models, counts the protocol
/// calls, and ignores the section size and perturbation arguments of the response queries.
class AffineLocal {
public:
    /// Driving data of a step: section kinematics of the two end faces.
    using drive_type = SectionDrive;
    /// Effective operator returned to the macro model.
    using response_type = SectionResponse;

    /// Complete state of the model for checkpoint() and restore().
    struct Checkpoint {
        SectionDrive applied_driving{};       ///< drive of the current trial
        SectionDrive committed_driving{};     ///< drive of the last committed state
        SectionResponse trial_response{};     ///< response of the last solve
        SectionResponse committed_response{}; ///< response of the last committed state
        bool has_trial{false};                ///< whether a trial is pending
        /// Who commits the trial of solve_step.
        solve::CommitRule commit_rule{solve::CommitRule::automatic};
        int num_solves{0};   ///< solve_step calls [-]
        int num_commits{0};  ///< commit calls [-]
        int num_finishes{0}; ///< finish_step calls [-]

        /// Empty: every field has a form as bytes (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const noexcept { return {}; }
        /// Appends the bytes of the state.
        void write(util::ByteWriter& out) const { mat::detail::write_value(out, *this); }
        /// Replaces the state with that of the bytes that write appended.
        void read(util::ByteReader& in) { mat::detail::read_value(in, *this); }

        /// Lists the fields to be written as bytes (mat::Archivable).
        template <class Visitor>
        void each_variable(Visitor&& visit)
        {
            visit(applied_driving, committed_driving, trial_response, committed_response, has_trial,
                  commit_rule, num_solves, num_commits, num_finishes);
        }
    };

    /// Checkpoint type that the LocalModel concept requires.
    using checkpoint_type = Checkpoint;

private:
    /// Macro element that hosts the site.
    std::size_t parent_element_id_{0};
    /// Section tangent D = ∂S/∂e [F, F·L, F·L²]; the identity by default.
    Eigen::Matrix<double, 6, 6> tangent_{Eigen::Matrix<double, 6, 6>::Identity()};
    /// Resultants b at e = 0 [F, F·L].
    Eigen::Vector<double, 6> bias_{Eigen::Vector<double, 6>::Zero()};

    /// Drive set by the last drive() or restored by revert().
    SectionDrive applied_driving_{};
    /// Drive of the last committed state.
    SectionDrive committed_driving_{};
    /// Response of the last solve_step.
    SectionResponse trial_response_{};
    /// Response of the last committed state.
    SectionResponse committed_response_{};

    /// Who commits the trial of solve_step: automatic commits it at once.
    solve::CommitRule commit_rule_{solve::CommitRule::automatic};
    /// Whether a solved trial is pending.
    bool has_trial_{false};
    /// Number of solve_step calls [-].
    int solve_calls_{0};
    /// Number of commit calls [-].
    int commit_calls_{0};
    /// Number of finish_step calls [-].
    int finish_calls_{0};

    /// Generalized strain [ε₀, κ_y, κ_z, γ_y, γ_z, θ_x′] of a section state [-, 1/L].
    [[nodiscard]] static Eigen::Vector<double, 6> generalized_strain_(const SectionKinematics& kin)
    {
        Eigen::Vector<double, 6> e;
        e << kin.eps_0, kin.kappa_y, kin.kappa_z, kin.gamma_y, kin.gamma_z, kin.twist;
        return e;
    }

    /// Strain e = ½ (e_A + e_B) that the law reads from a drive [-, 1/L].
    [[nodiscard]] static Eigen::Vector<double, 6>
    reduced_driving_strain_(const SectionDrive& driving)
    {
        return 0.5 * (generalized_strain_(driving.face_a) + generalized_strain_(driving.face_b));
    }

    /// Response of the law at a drive: strain_ref = e, tangent = D, forces = b + D e.
    ///
    /// The status is ok, the operator is labeled consistent with the homogenization label
    /// volume_average and no tangent check, and the spectral diagnostics are refreshed.
    [[nodiscard]] SectionResponse build_response_(const SectionDrive& driving) const
    {
        SectionResponse response;
        response.strain_ref = reduced_driving_strain_(driving);
        response.tangent = tangent_;
        response.forces = bias_ + tangent_ * response.strain_ref;
        response.status = ResponseStatus::ok;
        response.homogenization = Homogenization::volume_average;
        response.correction = Correction::none;
        response.consistent = true;
        response.scheme = TangentScheme::unknown;
        response.requested = TangentMode::condensed;
        response.condensation.status = CondensationStatus::not_attempted;
        response.check.status = CheckStatus::not_requested;
        response.check.norm = Norm::state_weighted;
        response.tangent_column_valid = {true, true, true, true, true, true};
        response.column_central = {true, true, true, true, true, true};
        refresh_spectrum(response);
        return response;
    }

    /// The pending trial response, or the committed one when there is none.
    [[nodiscard]] const SectionResponse& active_response_() const
    {
        return has_trial_ ? trial_response_ : committed_response_;
    }

public:
    /// Model with D = I, b = 0 and element id 0.
    AffineLocal() = default;

    /// Model with a given law; the committed response is the law at zero strain, forces = b.
    ///
    /// \param parent_element_id  macro element that hosts the site
    /// \param tangent            section tangent D [F, F·L, F·L²]
    /// \param bias               resultants b at zero strain [F, F·L]
    explicit AffineLocal(std::size_t parent_element_id,
                         const Eigen::Matrix<double, 6, 6>& tangent,
                         const Eigen::Vector<double, 6>& bias = Eigen::Vector<double, 6>::Zero())
        : parent_element_id_{parent_element_id},
          tangent_{tangent},
          bias_{bias},
          committed_response_{build_response_(committed_driving_)}
    {
    }

    /// Sets the drive of the next solve from the section states of the two end faces.
    ///
    /// \param kin_A  section state at ξ = −1 (face_a)
    /// \param kin_B  section state at ξ = +1 (face_b)
    void drive(const SectionKinematics& kin_A, const SectionKinematics& kin_B)
    {
        applied_driving_.face_a = kin_A;
        applied_driving_.face_b = kin_B;
    }

    /// Sets the drive of the next solve, as drive(driving.face_a, driving.face_b).
    ///
    /// \param driving  section states of the two end faces
    void apply_driving_state(const SectionDrive& driving) { drive(driving.face_a, driving.face_b); }

    /// Evaluates the law at the applied drive as the trial response.
    ///
    /// With solve::CommitRule::automatic, the trial is committed at once (commit).
    ///
    /// \return a converged report; the pseudo-time argument is not used
    [[nodiscard]] AffineReport solve_step(double)
    {
        ++solve_calls_;
        trial_response_ = build_response_(applied_driving_);
        has_trial_ = true;
        if (commit_rule_ == solve::CommitRule::automatic) {
            commit();
        }
        return {.converged = true};
    }

    /// Tangent D of the active response; the size and perturbation arguments are not used.
    [[nodiscard]] Eigen::Matrix<double, 6, 6> tangent(double, double, double) const
    {
        return active_response_().tangent;
    }

    /// Resultants of the active response [F, F·L]; the size arguments are not used.
    [[nodiscard]] Eigen::Vector<double, 6> resultants(double, double) const
    {
        return active_response_().forces;
    }

    /// Active response (trial if pending, else committed); the arguments are not used.
    [[nodiscard]] SectionResponse response(double, double, double) const
    {
        return active_response_();
    }

    /// Active response, as response(); the request is not used.
    [[nodiscard]] SectionResponse effective_operator(const SectionRequest&) const
    {
        return active_response_();
    }

    /// Commits the active response and the applied drive, clears the trial and counts the call.
    ///
    /// Without a pending trial the committed response stays and only the drive is committed.
    void commit()
    {
        committed_response_ = active_response_();
        committed_driving_ = applied_driving_;
        has_trial_ = false;
        ++commit_calls_;
    }

    /// Discards the trial: the applied drive and the trial response return to the committed
    /// ones.
    void revert()
    {
        applied_driving_ = committed_driving_;
        trial_response_ = committed_response_;
        has_trial_ = false;
    }

    /// Counts the end of a macro step; the state does not change.
    void finish_step(double) { ++finish_calls_; }

    /// Sets who commits the trial of solve_step.
    ///
    /// \param rule  solve::CommitRule::automatic to commit in solve_step
    void set_commit_rule(solve::CommitRule rule) { commit_rule_ = rule; }

    /// Copy of the complete state.
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return {applied_driving_,    committed_driving_, trial_response_,
                committed_response_, has_trial_,         commit_rule_,
                solve_calls_,        commit_calls_,      finish_calls_};
    }

    /// Restores a state taken by checkpoint(), counters included. The law (D, b) is kept.
    ///
    /// \param checkpoint  state to restore
    void restore(const checkpoint_type& checkpoint)
    {
        applied_driving_ = checkpoint.applied_driving;
        committed_driving_ = checkpoint.committed_driving;
        trial_response_ = checkpoint.trial_response;
        committed_response_ = checkpoint.committed_response;
        has_trial_ = checkpoint.has_trial;
        commit_rule_ = checkpoint.commit_rule;
        solve_calls_ = checkpoint.num_solves;
        commit_calls_ = checkpoint.num_commits;
        finish_calls_ = checkpoint.num_finishes;
    }

    /// Macro element that hosts the site.
    [[nodiscard]] std::size_t element_id() const { return parent_element_id_; }

    /// Number of solve_step calls [-].
    [[nodiscard]] int num_solves() const noexcept { return solve_calls_; }
    /// Number of commit calls [-].
    [[nodiscard]] int num_commits() const noexcept { return commit_calls_; }
    /// Number of finish_step calls [-].
    [[nodiscard]] int num_finishes() const noexcept { return finish_calls_; }
};

/// AffineLocal runs concurrently under OpenMPExecutor.
///
/// The model is plain Eigen arithmetic on its own members: it makes no PETSc call and shares no
/// state between instances.
template <>
inline constexpr bool thread_safe_local<AffineLocal> = true;

// AffineLocal models GenericLocal with the section drive, request and response, and
// LocalModel, the protocol that fe2::Analysis drives.
static_assert(GenericLocal<AffineLocal, SectionDrive, SectionRequest, SectionResponse>,
              "AffineLocal must satisfy GenericLocal");

static_assert(LocalModel<AffineLocal>, "AffineLocal must satisfy LocalModel");

} // namespace fall_n::fe2
