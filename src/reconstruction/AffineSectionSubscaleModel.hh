#ifndef FALL_N_SRC_RECONSTRUCTION_AFFINE_SECTION_SUBSCALE_MODEL_HH
#define FALL_N_SRC_RECONSTRUCTION_AFFINE_SECTION_SUBSCALE_MODEL_HH

#include <cstddef>

#include <Eigen/Dense>

#include "LocalModelAdapter.hh"
#include "../analysis/MicroSolveExecutor.hh"

namespace fall_n::fe2 {

struct AffineReport {
    bool converged{true};
};

class AffineLocal {
public:
    using drive_type = SectionDrive;
    using response_type = SectionResponse;

    struct checkpoint_type {
        SectionDrive applied_driving{};
        SectionDrive committed_driving{};
        SectionResponse trial_response{};
        SectionResponse committed_response{};
        bool has_trial{false};
        bool auto_commit{true};
        int num_solves{0};
        int num_commits{0};
        int num_finishes{0};
    };

private:
    std::size_t parent_element_id_{0};
    Eigen::Matrix<double, 6, 6> tangent_{
        Eigen::Matrix<double, 6, 6>::Identity()};
    Eigen::Vector<double, 6> bias_{Eigen::Vector<double, 6>::Zero()};

    SectionDrive applied_driving_{};
    SectionDrive committed_driving_{};
    SectionResponse trial_response_{};
    SectionResponse committed_response_{};

    bool auto_commit_{true};
    bool has_trial_{false};
    int solve_calls_{0};
    int commit_trial_calls_{0};
    int end_of_step_calls_{0};

    [[nodiscard]] static Eigen::Vector<double, 6>
    generalized_strain_(const SectionKinematics& kin)
    {
        Eigen::Vector<double, 6> e;
        e << kin.eps_0,
             kin.kappa_y,
             kin.kappa_z,
             kin.gamma_y,
             kin.gamma_z,
             kin.twist;
        return e;
    }

    [[nodiscard]] static Eigen::Vector<double, 6>
    reduced_driving_strain_(const SectionDrive& driving)
    {
        return 0.5 * (
            generalized_strain_(driving.face_a)
          + generalized_strain_(driving.face_b));
    }

    [[nodiscard]] SectionResponse
    build_response_(const SectionDrive& driving) const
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
        response.requested =
            TangentMode::condensed;
        response.condensed_tangent_status =
            CondensationStatus::not_attempted;
        response.tangent_validation_status =
            CheckStatus::not_requested;
        response.tangent_validation_norm =
            Norm::state_weighted;
        response.tangent_column_valid = {true, true, true, true, true, true};
        response.tangent_column_central = {true, true, true, true, true, true};
        refresh_spectrum(response);
        return response;
    }

    [[nodiscard]] const SectionResponse& active_response_() const
    {
        return has_trial_ ? trial_response_ : committed_response_;
    }

public:
    AffineLocal() = default;

    explicit AffineLocal(
        std::size_t parent_element_id,
        const Eigen::Matrix<double, 6, 6>& tangent,
        const Eigen::Vector<double, 6>& bias =
            Eigen::Vector<double, 6>::Zero())
        : parent_element_id_{parent_element_id}
        , tangent_{tangent}
        , bias_{bias}
        , committed_response_{build_response_(committed_driving_)}
    {}

    void drive(const SectionKinematics& kin_A,
                           const SectionKinematics& kin_B)
    {
        applied_driving_.face_a = kin_A;
        applied_driving_.face_b = kin_B;
    }

    void apply_driving_state(const SectionDrive& driving)
    {
        drive(driving.face_a, driving.face_b);
    }

    [[nodiscard]] AffineReport solve_step(double)
    {
        ++solve_calls_;
        trial_response_ = build_response_(applied_driving_);
        has_trial_ = true;
        if (auto_commit_) {
            commit_trial_state();
        }
        return {.converged = true};
    }

    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent(double, double, double) const
    {
        return active_response_().tangent;
    }

    [[nodiscard]] Eigen::Vector<double, 6>
    resultants(double, double) const
    {
        return active_response_().forces;
    }

    [[nodiscard]] SectionResponse
    response(double, double, double) const
    {
        return active_response_();
    }

    [[nodiscard]] SectionResponse
    effective_operator(const SectionRequest&) const
    {
        return active_response_();
    }

    void commit()
    {
        committed_response_ = active_response_();
        committed_driving_ = applied_driving_;
        has_trial_ = false;
    }

    void revert()
    {
        applied_driving_ = committed_driving_;
        trial_response_ = committed_response_;
        has_trial_ = false;
    }

    void commit_trial_state()
    {
        committed_response_ = trial_response_;
        committed_driving_ = applied_driving_;
        has_trial_ = false;
        ++commit_trial_calls_;
    }

    void finish_step(double)
    {
        ++end_of_step_calls_;
    }

    void set_auto_commit(bool enabled)
    {
        auto_commit_ = enabled;
    }

    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return {
            applied_driving_,
            committed_driving_,
            trial_response_,
            committed_response_,
            has_trial_,
            auto_commit_,
            solve_calls_,
            commit_trial_calls_,
            end_of_step_calls_
        };
    }

    void restore(const checkpoint_type& checkpoint)
    {
        applied_driving_ = checkpoint.applied_driving;
        committed_driving_ = checkpoint.committed_driving;
        trial_response_ = checkpoint.trial_response;
        committed_response_ = checkpoint.committed_response;
        has_trial_ = checkpoint.has_trial;
        auto_commit_ = checkpoint.auto_commit;
        solve_calls_ = checkpoint.num_solves;
        commit_trial_calls_ = checkpoint.num_commits;
        end_of_step_calls_ = checkpoint.num_finishes;
    }

    [[nodiscard]] std::size_t element_id() const
    {
        return parent_element_id_;
    }

    [[nodiscard]] int num_solves() const noexcept { return solve_calls_; }
    [[nodiscard]] int num_commits() const noexcept
    {
        return commit_trial_calls_;
    }
    [[nodiscard]] int num_finishes() const noexcept
    {
        return end_of_step_calls_;
    }
};

// The affine model is plain Eigen arithmetic on its own members: it makes no PETSc call and
// shares no state between instances, so OpenMPExecutor may run several of them at once.
template <>
inline constexpr bool thread_safe_local<AffineLocal> = true;

static_assert(
    RequestedSubscaleModel<
        AffineLocal,
        SectionDrive,
        SectionRequest,
        SectionResponse>,
    "AffineSectionSubscaleModel must satisfy the generic requested subscale "
    "contract");

static_assert(
    LocalModel<AffineLocal>,
    "AffineSectionSubscaleModel must satisfy the current FE2 section-local "
    "contract");

}  // namespace fall_n::fe2

#endif // FALL_N_SRC_RECONSTRUCTION_AFFINE_SECTION_SUBSCALE_MODEL_HH
