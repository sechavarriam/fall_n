#ifndef FALL_N_SRC_VALIDATION_SEISMIC_FE2_LOCAL_MODEL_VARIANT_HH
#define FALL_N_SRC_VALIDATION_SEISMIC_FE2_LOCAL_MODEL_VARIANT_HH

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "src/reconstruction/NonlinearSubModelEvolver.hh"
#include "src/validation/ManagedXfemSubscaleEvolver.hh"

namespace fall_n {

enum class SeismicFE2LocalFamily {
    managed_xfem,
    continuum_kobathe_hex20,
    continuum_kobathe_hex27
};

enum class SeismicFE2ContinuumKinematics {
    small_strain,
    total_lagrangian,
    updated_lagrangian,
    corotational
};

[[nodiscard]] inline std::string_view to_string(
    SeismicFE2LocalFamily family) noexcept
{
    switch (family) {
        case SeismicFE2LocalFamily::managed_xfem:
            return "managed-xfem";
        case SeismicFE2LocalFamily::continuum_kobathe_hex20:
            return "continuum-kobathe-hex20";
        case SeismicFE2LocalFamily::continuum_kobathe_hex27:
            return "continuum-kobathe-hex27";
    }
    return "unknown";
}

[[nodiscard]] inline std::string_view to_string(
    SeismicFE2ContinuumKinematics kinematics) noexcept
{
    switch (kinematics) {
        case SeismicFE2ContinuumKinematics::small_strain:
            return "small";
        case SeismicFE2ContinuumKinematics::total_lagrangian:
            return "tl";
        case SeismicFE2ContinuumKinematics::updated_lagrangian:
            return "ul";
        case SeismicFE2ContinuumKinematics::corotational:
            return "corotational";
    }
    return "unknown";
}

[[nodiscard]] inline std::string_view continuum_kinematics_label(
    SeismicFE2ContinuumKinematics kinematics) noexcept
{
    switch (kinematics) {
        case SeismicFE2ContinuumKinematics::small_strain:
            return "SmallStrain";
        case SeismicFE2ContinuumKinematics::total_lagrangian:
            return "TotalLagrangian";
        case SeismicFE2ContinuumKinematics::updated_lagrangian:
            return "UpdatedLagrangian";
        case SeismicFE2ContinuumKinematics::corotational:
            return "Corotational";
    }
    return "UnknownKinematics";
}

}  // namespace fall_n

namespace fall_n::fe2 {

class LocalVariant {
public:
    using ManagedCheckpoint = XfemLocal::checkpoint_type;
    using ContinuumCheckpoint = NonlinearSubModelEvolver::checkpoint_type;
    using ContinuumTLCheckpoint =
        TotalLagrangianNonlinearSubModelEvolver::checkpoint_type;
    using ContinuumULCheckpoint =
        UpdatedLagrangianNonlinearSubModelEvolver::checkpoint_type;
    using ContinuumCRCheckpoint =
        CorotationalNonlinearSubModelEvolver::checkpoint_type;

    struct checkpoint_type {
        std::variant<ManagedCheckpoint,
                     ContinuumCheckpoint,
                     ContinuumTLCheckpoint,
                     ContinuumULCheckpoint,
                     ContinuumCRCheckpoint> local{};
        SectionResponse last_response{};
        SiteSample sample{};
        PatchSpec patch{};
        Transition transition{};
        bool has_last_response{false};
        bool has_sample{false};
    };

private:
    std::variant<XfemLocal,
                 NonlinearSubModelEvolver,
                 TotalLagrangianNonlinearSubModelEvolver,
                 UpdatedLagrangianNonlinearSubModelEvolver,
                 CorotationalNonlinearSubModelEvolver> model_;
    SeismicFE2LocalFamily family_{SeismicFE2LocalFamily::managed_xfem};
    SeismicFE2ContinuumKinematics continuum_kinematics_{
        SeismicFE2ContinuumKinematics::small_strain};
    SectionResponse last_response_{};
    bool has_last_response_{false};
    SiteSample audit_boundary_sample_{};
    PatchSpec audit_patch_{};
    Transition audit_transition_control_{};
    bool has_audit_sample_{false};

public:
    explicit LocalVariant(XfemLocal model)
        : model_{std::move(model)}
        , family_{SeismicFE2LocalFamily::managed_xfem}
        , continuum_kinematics_{SeismicFE2ContinuumKinematics::small_strain}
    {}

    LocalVariant(NonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{SeismicFE2ContinuumKinematics::small_strain}
    {}

    LocalVariant(TotalLagrangianNonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{
              SeismicFE2ContinuumKinematics::total_lagrangian}
    {}

    LocalVariant(UpdatedLagrangianNonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{
              SeismicFE2ContinuumKinematics::updated_lagrangian}
    {}

    LocalVariant(CorotationalNonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{
              SeismicFE2ContinuumKinematics::corotational}
    {}

    LocalVariant(LocalVariant&&) noexcept = default;
    LocalVariant& operator=(LocalVariant&&) noexcept =
        default;
    LocalVariant(const LocalVariant&) = delete;
    LocalVariant& operator=(const LocalVariant&) = delete;

    [[nodiscard]] SeismicFE2LocalFamily family() const noexcept
    {
        return family_;
    }

    [[nodiscard]] SeismicFE2ContinuumKinematics
    kinematics() const noexcept
    {
        return continuum_kinematics_;
    }

    void drive(const SectionKinematics& kin_A,
                           const SectionKinematics& kin_B)
    {
        audit_boundary_sample_.curvature_y =
            0.5 * (kin_A.kappa_y + kin_B.kappa_y);
        audit_boundary_sample_.curvature_z =
            0.5 * (kin_A.kappa_z + kin_B.kappa_z);
        audit_boundary_sample_.axial_strain =
            0.5 * (kin_A.eps_0 + kin_B.eps_0);
        audit_boundary_sample_.imposed_rotation_y_rad =
            kin_B.kappa_y - kin_A.kappa_y;
        audit_boundary_sample_.imposed_rotation_z_rad =
            kin_B.kappa_z - kin_A.kappa_z;
        has_audit_sample_ = true;
        std::visit([&](auto& model) {
            model.drive(kin_A, kin_B);
        }, model_);
    }

    void set_macro_state(const SectionState& state)
    {
        audit_boundary_sample_.site = state.site.element_id;
        audit_boundary_sample_.z_over_l = std::clamp(
            0.5 * (state.site.xi + 1.0), 0.0, 1.0);
        audit_boundary_sample_.axial_strain = state.strain[0];
        audit_boundary_sample_.curvature_y = state.strain[1];
        audit_boundary_sample_.curvature_z = state.strain[2];
        audit_boundary_sample_.imposed_rotation_y_rad = state.strain[1];
        audit_boundary_sample_.imposed_rotation_z_rad = state.strain[2];
        audit_boundary_sample_.macro_moment_y_mn_m = state.forces[1];
        audit_boundary_sample_.macro_moment_z_mn_m = state.forces[2];
        audit_boundary_sample_.macro_base_shear_mn =
            std::hypot(state.forces[3], state.forces[4]);
        has_audit_sample_ = true;
        std::visit([&](auto& model) {
            if constexpr (requires { model.set_macro_state(state); }) {
                model.set_macro_state(state);
            }
        }, model_);
    }

    void set_tangent_mode(TangentMode mode) noexcept
    {
        std::visit([&](auto& model) {
            model.set_tangent_mode(mode);
        }, model_);
    }

    void set_fd_tangent(
        FdTangentOptions settings) noexcept
    {
        std::visit([&](auto& model) {
            if constexpr (requires {
                              model.set_fd_tangent(
                                  settings);
                          }) {
                model.set_fd_tangent(settings);
            }
        }, model_);
    }

    [[nodiscard]] SolveReport solve_step(double time)
    {
        audit_boundary_sample_.time = time;
        audit_boundary_sample_.physical_time = time;
        audit_boundary_sample_.index =
            static_cast<std::size_t>(std::max(num_steps(), 0));
        return std::visit([&](auto& model) {
            return model.solve_step(time);
        }, model_);
    }

    [[nodiscard]] SectionResponse
    response(double width, double height, double h_pert = 1.0e-6)
    {
        last_response_ = std::visit([&](auto& model) {
            return model.response(width, height, h_pert);
        }, model_);
        has_last_response_ = true;
        return last_response_;
    }

    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent(double width, double height, double h_pert = 1.0e-6)
    {
        return response(width, height, h_pert).tangent;
    }

    [[nodiscard]] Eigen::Vector<double, 6>
    resultants(double width, double height)
    {
        return response(width, height).forces;
    }

    [[nodiscard]] SectionResponse last_response() const
    {
        return has_last_response_ ? last_response_
                                  : SectionResponse{};
    }

    [[nodiscard]] const SolveReport& last_report() const noexcept
    {
        return std::visit([](const auto& model)
            -> const SolveReport& {
            return model.last_report();
        }, model_);
    }

    [[nodiscard]] const SiteSample&
    last_sample() const noexcept
    {
        return std::visit([&](const auto& model)
            -> const SiteSample& {
            if constexpr (requires { model.last_sample(); }) {
                return model.last_sample();
            } else {
                return audit_boundary_sample_;
            }
        }, model_);
    }

    [[nodiscard]] bool has_committed_sample() const noexcept
    {
        return std::visit([&](const auto& model) {
            if constexpr (requires { model.has_committed_sample(); }) {
                return model.has_committed_sample();
            } else {
                return has_audit_sample_;
            }
        }, model_);
    }

    [[nodiscard]] const PatchSpec& patch() const noexcept
    {
        return std::visit([&](const auto& model)
            -> const PatchSpec& {
            if constexpr (requires { model.patch(); }) {
                return model.patch();
            } else {
                return audit_patch_;
            }
        }, model_);
    }

    [[nodiscard]] const Transition&
    last_transition() const noexcept
    {
        return std::visit([&](const auto& model)
            -> const Transition& {
            if constexpr (requires { model.last_transition(); }) {
                return model.last_transition();
            } else {
                return audit_transition_control_;
            }
        }, model_);
    }

    void commit()
    {
        std::visit([](auto& model) { model.commit(); }, model_);
    }

    void revert()
    {
        std::visit([](auto& model) { model.revert(); }, model_);
    }

    void commit_trial_state()
    {
        std::visit([](auto& model) { model.commit_trial_state(); }, model_);
    }

    void finish_step(double time)
    {
        std::visit([&](auto& model) { model.finish_step(time); }, model_);
    }

    void set_auto_commit(bool enabled) noexcept
    {
        std::visit([&](auto& model) { model.set_auto_commit(enabled); },
                   model_);
    }

    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint{};
        checkpoint.last_response = last_response_;
        checkpoint.has_last_response = has_last_response_;
        checkpoint.sample = audit_boundary_sample_;
        checkpoint.patch = audit_patch_;
        checkpoint.transition = audit_transition_control_;
        checkpoint.has_sample = has_audit_sample_;
        std::visit([&](const auto& model) {
            checkpoint.local = model.checkpoint();
        }, model_);
        return checkpoint;
    }

    void restore(const checkpoint_type& checkpoint)
    {
        last_response_ = checkpoint.last_response;
        has_last_response_ = checkpoint.has_last_response;
        audit_boundary_sample_ = checkpoint.sample;
        audit_patch_ = checkpoint.patch;
        audit_transition_control_ = checkpoint.transition;
        has_audit_sample_ = checkpoint.has_sample;
        std::visit([&](auto& model) {
            using ModelT = std::remove_cvref_t<decltype(model)>;
            using CheckpointT = typename ModelT::checkpoint_type;
            if (const auto* cp = std::get_if<CheckpointT>(
                    &checkpoint.local))
            {
                model.restore(*cp);
            }
        }, model_);
    }

    [[nodiscard]] std::size_t element_id() const noexcept
    {
        return std::visit([](const auto& model) {
            return model.element_id();
        }, model_);
    }

    [[nodiscard]] int num_steps() const noexcept
    {
        return std::visit([](const auto& model) {
            return model.num_steps();
        }, model_);
    }

    [[nodiscard]] mat::CrackReport crack_summary() const noexcept
    {
        return std::visit([](const auto& model) {
            return model.crack_summary();
        }, model_);
    }

    [[nodiscard]] const std::vector<
        PlaneRecord>&
    plane_records() const noexcept
    {
        static const std::vector<
            PlaneRecord> empty{};
        return std::visit([](const auto& model)
            -> const std::vector<
                PlaneRecord>& {
            if constexpr (requires { model.plane_records(); }) {
                return model.plane_records();
            } else {
                return empty;
            }
        }, model_);
    }

    void write_cell_volumes(
        const std::filesystem::path& path) const
    {
        std::visit([&](const auto& model) {
            if constexpr (requires {
                              model.write_cell_volumes(
                                  path);
                          }) {
                model.write_cell_volumes(path);
            }
        }, model_);
    }

    [[nodiscard]] std::size_t num_active_planes() const noexcept
    {
        return std::visit([](const auto& model) -> std::size_t {
            if constexpr (requires { model.num_active_planes(); }) {
                return model.num_active_planes();
            } else {
                return 0;
            }
        }, model_);
    }

    [[nodiscard]] int last_plane_id() const noexcept
    {
        return std::visit([](const auto& model) -> int {
            if constexpr (requires { model.last_plane_id(); }) {
                return model.last_plane_id();
            } else {
                return 0;
            }
        }, model_);
    }

    [[nodiscard]] mat::CrackReport trial_cracks() const noexcept
    {
        return std::visit([](const auto& model) {
            if constexpr (requires {
                              model.trial_cracks();
                          }) {
                return model.trial_cracks();
            } else {
                return model.crack_summary();
            }
        }, model_);
    }

    void set_vtk_root(const std::filesystem::path& root)
    {
        std::visit([&](auto& model) {
            if constexpr (requires { model.set_vtk_root(root); }) {
                model.set_vtk_root(root);
            }
        }, model_);
    }

    void set_crack_filter(io::vtk::CrackFilter mode) noexcept
    {
        std::visit([&](auto& model) {
            if constexpr (requires { model.set_crack_filter(mode); }) {
                model.set_crack_filter(mode);
            }
        }, model_);
    }

    void set_point_fields(
        io::vtk::FieldSet profile) noexcept
    {
        std::visit([&](auto& model) {
            if constexpr (requires {
                              model.set_point_fields(profile);
                          }) {
                model.set_point_fields(profile);
            }
        }, model_);
    }

    void set_placement(io::vtk::Placement frame) noexcept
    {
        std::visit([&](auto& model) {
            if constexpr (requires { model.set_placement(frame); }) {
                model.set_placement(frame);
            }
        }, model_);
    }

    void set_vtk_emit_volume_fields(bool value) noexcept
    {
        std::visit([&](auto& model) {
            if constexpr (requires {
                              model.set_vtk_emit_volume_fields(value);
                          }) {
                model.set_vtk_emit_volume_fields(value);
            }
        }, model_);
    }

    [[nodiscard]] ReducedRCManagedXfemLocalVTKSnapshot write_vtk(
        double time,
        int step,
        double visual_scale = 0.0)
    {
        return std::visit([&](auto& model) {
            return model.write_vtk(time, step, visual_scale);
        }, model_);
    }

    void finalize()
    {
        std::visit([](auto& model) { model.finalize(); }, model_);
    }
};

}  // namespace fall_n::fe2

#endif // FALL_N_SRC_VALIDATION_SEISMIC_FE2_LOCAL_MODEL_VARIANT_HH
