#pragma once

/// \file
/// fe2::LocalVariant, the closed set of local models that one FE² site may host
/// [FeyelChaboche2000_FE2]: the XFEM patch model XfemLocal and the continuum model ContinuumLocal
/// with small-strain, total Lagrangian, updated Lagrangian or corotational cells, held in one
/// std::variant that forwards the local-model protocol (LocalModel) and the optional output
/// members. Also the labels of the family (SeismicFE2LocalFamily) and of the continuum
/// kinematics (SeismicFE2ContinuumKinematics) of the held model.

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/XfemLocal.hh>

namespace fall_n {

/// Family of the local model that an FE² site hosts, as a run records it.
///
/// The value is a label given to LocalVariant by its caller; the variant does not check it
/// against the mesh of the model.
enum class SeismicFE2LocalFamily {
    /// XFEM patch model (XfemLocal): 8-node hexahedra with cohesive crack planes.
    managed_xfem,
    /// Continuum model (ContinuumLocal) with 20-node hexahedra and Ko–Bathe concrete.
    continuum_kobathe_hex20,
    /// Continuum model (ContinuumLocal) with 27-node hexahedra and Ko–Bathe concrete.
    continuum_kobathe_hex27
};

/// Kinematics of the concrete cells of a continuum local model.
///
/// The XFEM patch model is small-strain and reports small_strain.
enum class SeismicFE2ContinuumKinematics {
    /// Small strain (kin::SmallStrain).
    small_strain,
    /// Total Lagrangian (kin::TotalLagrangian).
    total_lagrangian,
    /// Updated Lagrangian (kin::UpdatedLagrangian).
    updated_lagrangian,
    /// Corotational (kin::detail::Corotational).
    corotational
};

/// Label of a local-model family, as written to output files.
///
/// \param family  family
/// \return "managed-xfem", "continuum-kobathe-hex20" or "continuum-kobathe-hex27"; "unknown" for
///         a value outside the enumeration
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

/// Short label of a continuum kinematics, as written to output files and command lines.
///
/// \param kinematics  kinematics
/// \return "small", "tl", "ul" or "corotational"; "unknown" for a value outside the enumeration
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

/// Long label of a continuum kinematics: the name of its kin policy type.
///
/// \param kinematics  kinematics
/// \return "SmallStrain", "TotalLagrangian", "UpdatedLagrangian" or "Corotational";
///         "UnknownKinematics" for a value outside the enumeration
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

/// Local model of one FE² site, chosen at run time from a closed set: the XFEM patch model
/// XfemLocal or the continuum model ContinuumLocal with one of four cell kinematics.
///
/// The members of the local-model protocol (LocalModel) go to the held model through std::visit.
/// The optional members (set_macro_state, set_fd_tangent, the plane and VTK members, and the
/// sample, patch and transition queries) go to the held model when it has them. Otherwise a
/// setter does nothing and a query returns a neutral value or the state that the variant keeps
/// itself.
///
/// That state is a boundary sample that drive, set_macro_state and solve_step fill for the
/// alternatives without last_sample(), a PatchSpec and a Transition that stay at their defaults,
/// and the last response. The sample is a record, not a boundary that any model reads.
///
/// The object is movable and not copyable, like the models it holds.
class LocalVariant {
public:
    /// Checkpoint of the XFEM patch alternative.
    using ManagedCheckpoint = XfemLocal::checkpoint_type;
    /// Checkpoint of the small-strain continuum alternative.
    using ContinuumCheckpoint = NonlinearSubModelEvolver::checkpoint_type;
    /// Checkpoint of the total Lagrangian continuum alternative.
    using ContinuumTLCheckpoint =
        TotalLagrangianNonlinearSubModelEvolver::checkpoint_type;
    /// Checkpoint of the updated Lagrangian continuum alternative.
    using ContinuumULCheckpoint =
        UpdatedLagrangianNonlinearSubModelEvolver::checkpoint_type;
    /// Checkpoint of the corotational continuum alternative.
    using ContinuumCRCheckpoint =
        CorotationalNonlinearSubModelEvolver::checkpoint_type;

    /// Value copy of the whole state: the checkpoint of the held model and the state that the
    /// variant keeps itself.
    struct checkpoint_type {
        /// Checkpoint of the held model, of the alternative that matches it.
        std::variant<ManagedCheckpoint,
                     ContinuumCheckpoint,
                     ContinuumTLCheckpoint,
                     ContinuumULCheckpoint,
                     ContinuumCRCheckpoint> local{};
        /// Last response returned by response().
        SectionResponse last_response{};
        /// Boundary sample recorded by the variant.
        SiteSample sample{};
        /// Patch returned by patch() for an alternative without one (a default PatchSpec).
        PatchSpec patch{};
        /// Transition returned by last_transition() for an alternative without one (a default
        /// Transition).
        Transition transition{};
        /// last_response holds a response.
        bool has_last_response{false};
        /// sample holds a recorded sample.
        bool has_sample{false};
    };

private:
    /// The held local model.
    std::variant<XfemLocal,
                 NonlinearSubModelEvolver,
                 TotalLagrangianNonlinearSubModelEvolver,
                 UpdatedLagrangianNonlinearSubModelEvolver,
                 CorotationalNonlinearSubModelEvolver> model_;
    /// Family label given at construction.
    SeismicFE2LocalFamily family_{SeismicFE2LocalFamily::managed_xfem};
    /// Cell kinematics of the held model, set by the constructor overload.
    SeismicFE2ContinuumKinematics continuum_kinematics_{
        SeismicFE2ContinuumKinematics::small_strain};
    /// Last response returned by response().
    SectionResponse last_response_{};
    /// last_response_ holds a response.
    bool has_last_response_{false};
    /// Boundary sample recorded by drive, set_macro_state and solve_step; last_sample() returns
    /// it for the alternatives without last_sample().
    SiteSample audit_boundary_sample_{};
    /// Patch returned by patch() for the alternatives without one; nothing sets it but restore,
    /// so it stays a default PatchSpec.
    PatchSpec audit_patch_{};
    /// Transition returned by last_transition() for the alternatives without one; nothing sets
    /// it but restore, so it stays a default Transition.
    Transition audit_transition_control_{};
    /// The variant has recorded a boundary sample.
    bool has_audit_sample_{false};

public:
    /// Holds an XFEM patch local model; the family is managed_xfem and the kinematics
    /// small_strain.
    ///
    /// \warning The XFEM local model of fe2 is experimental in this release and has not been
    /// validated against experiments.
    ///
    /// \param model  local model, moved in
    explicit LocalVariant(XfemLocal model)
        : model_{std::move(model)}
        , family_{SeismicFE2LocalFamily::managed_xfem}
        , continuum_kinematics_{SeismicFE2ContinuumKinematics::small_strain}
    {}

    /// Holds a small-strain continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label, continuum_kobathe_hex20 or continuum_kobathe_hex27 after the
    ///                cells of the model (not checked)
    LocalVariant(NonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{SeismicFE2ContinuumKinematics::small_strain}
    {}

    /// Holds a total Lagrangian continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label after the cells of the model (not checked)
    LocalVariant(TotalLagrangianNonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{
              SeismicFE2ContinuumKinematics::total_lagrangian}
    {}

    /// Holds an updated Lagrangian continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label after the cells of the model (not checked)
    LocalVariant(UpdatedLagrangianNonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{
              SeismicFE2ContinuumKinematics::updated_lagrangian}
    {}

    /// Holds a corotational continuum local model.
    ///
    /// \param model   local model, moved in
    /// \param family  family label after the cells of the model (not checked)
    LocalVariant(CorotationalNonlinearSubModelEvolver model,
                         SeismicFE2LocalFamily family)
        : model_{std::move(model)}
        , family_{family}
        , continuum_kinematics_{
              SeismicFE2ContinuumKinematics::corotational}
    {}

    /// Moves the held model and the recorded state.
    LocalVariant(LocalVariant&&) noexcept = default;
    /// Moves the held model and the recorded state.
    LocalVariant& operator=(LocalVariant&&) noexcept =
        default;
    /// Not copyable: the held models own PETSc objects.
    LocalVariant(const LocalVariant&) = delete;
    /// Not copyable: the held models own PETSc objects.
    LocalVariant& operator=(const LocalVariant&) = delete;

    /// Family label given at construction.
    [[nodiscard]] SeismicFE2LocalFamily family() const noexcept
    {
        return family_;
    }

    /// Cell kinematics of the held model.
    [[nodiscard]] SeismicFE2ContinuumKinematics
    kinematics() const noexcept
    {
        return continuum_kinematics_;
    }

    /// Passes the end-face kinematics to the held model for the next solve_step.
    ///
    /// Also records in the variant's sample the averages of the two faces for the curvatures
    /// and the axial strain, and the differences κ_B − κ_A of the curvatures in the rotation
    /// fields. Those differences are in [1/L], not in [rad].
    ///
    /// \param kin_A  section kinematics at the element end ξ = −1 (face A)
    /// \param kin_B  section kinematics at the element end ξ = +1 (face B)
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

    /// Passes the macro section state of the site to the held model when it accepts one.
    ///
    /// Also records in the variant's sample: site = state.site.element_id (the index of the
    /// macro element), z_over_l = (ξ + 1)/2 clamped to [0, 1], the axial strain, the two
    /// curvatures, the two moments and the shear magnitude √(V_y² + V_z²). The rotation fields
    /// receive the curvatures κ_y, κ_z [1/L] unchanged.
    ///
    /// \param state  macro generalized strain and resultants at the site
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

    /// Sets the route by which the held model forms its section tangent D.
    ///
    /// \param mode  tangent route
    void set_tangent_mode(TangentMode mode) noexcept
    {
        std::visit([&](auto& model) {
            model.set_tangent_mode(mode);
        }, model_);
    }

    /// Sets the finite-difference options of the held model when it has them (XfemLocal); the
    /// continuum alternatives have no such member and ignore the call.
    ///
    /// \param settings  step rule and tolerances of the finite-difference tangent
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

    /// Solves the held model at the macro pseudo-time `time`.
    ///
    /// Records time and physical_time = time and index = num_steps() (0 when negative) in the
    /// variant's sample before the solve.
    ///
    /// \param time  macro pseudo-time [T or -]
    /// \return the report of the held model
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

    /// Homogenized section response of the held model, kept as the last response.
    ///
    /// \param width   section width b [L]
    /// \param height  section height [L]
    /// \param h_pert  finite-difference step h [-] (SectionRequest::h)
    /// \return the section resultants, the tangent D and their diagnostics
    [[nodiscard]] SectionResponse
    response(double width, double height, double h_pert = 1.0e-6)
    {
        last_response_ = std::visit([&](auto& model) {
            return model.response(width, height, h_pert);
        }, model_);
        has_last_response_ = true;
        return last_response_;
    }

    /// Section tangent D of response(width, height, h_pert), which it evaluates again.
    ///
    /// \param width   section width b [L]
    /// \param height  section height [L]
    /// \param h_pert  finite-difference step h [-]
    /// \return D (6 × 6), entry (i, j) in the dimension of s_i / ε̄_j
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent(double width, double height, double h_pert = 1.0e-6)
    {
        return response(width, height, h_pert).tangent;
    }

    /// Section resultants s of response(width, height), which it evaluates again.
    ///
    /// \param width   section width b [L]
    /// \param height  section height [L]
    /// \return s = (N, M_y, M_z, V_y, V_z, T) [F, F·L, F·L, F, F, F·L]
    [[nodiscard]] Eigen::Vector<double, 6>
    resultants(double width, double height)
    {
        return response(width, height).forces;
    }

    /// Last response returned by response(), or a default SectionResponse before the first.
    [[nodiscard]] SectionResponse last_response() const
    {
        return has_last_response_ ? last_response_
                                  : SectionResponse{};
    }

    /// Report of the last solve of the held model.
    [[nodiscard]] const SolveReport& last_report() const noexcept
    {
        return std::visit([](const auto& model)
            -> const SolveReport& {
            return model.last_report();
        }, model_);
    }

    /// Boundary sample of the last solve: that of the held model when it has one (XfemLocal),
    /// otherwise the sample recorded by the variant.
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

    /// Whether the held model has committed a sample (XfemLocal); for the other alternatives,
    /// whether the variant has recorded a sample, committed or not.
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

    /// Patch of the held model when it has one (XfemLocal), otherwise a default PatchSpec.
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

    /// Sub-step plan of the last solve of the held model when it has one (XfemLocal), otherwise
    /// a default Transition.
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

    /// Makes the current state of the held model its committed state (LocalModel protocol).
    void commit()
    {
        std::visit([](auto& model) { model.commit(); }, model_);
    }

    /// Asks the held model to return to its committed state (LocalModel protocol); what it
    /// restores depends on the alternative.
    void revert()
    {
        std::visit([](auto& model) { model.revert(); }, model_);
    }

    /// Commits the trial state of the last solve of the held model (LocalModel protocol).
    void commit_trial_state()
    {
        std::visit([](auto& model) { model.commit_trial_state(); }, model_);
    }

    /// End-of-step hook of the held model after an accepted macro step.
    ///
    /// \param time  macro pseudo-time of the step [T or -]
    void finish_step(double time)
    {
        std::visit([&](auto& model) { model.finish_step(time); }, model_);
    }

    /// With true, the held model commits its own trial state at the end of solve_step.
    ///
    /// \param enabled  commit after each converged solve
    void set_auto_commit(bool enabled) noexcept
    {
        std::visit([&](auto& model) { model.set_auto_commit(enabled); },
                   model_);
    }

    /// Value copy of the whole state: the checkpoint of the held model and the state of the
    /// variant.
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

    /// Puts a checkpoint back.
    ///
    /// The state of the variant is always restored. The held model is restored only when the
    /// checkpoint holds the alternative of the held model; a checkpoint of another alternative
    /// leaves the held model as it is, without an error.
    ///
    /// \param checkpoint  checkpoint taken by checkpoint()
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

    /// Index of the macro element that hosts the site.
    [[nodiscard]] std::size_t element_id() const noexcept
    {
        return std::visit([](const auto& model) {
            return model.element_id();
        }, model_);
    }

    /// Number of finished macro steps of the held model (finish_step calls) [-].
    [[nodiscard]] int num_steps() const noexcept
    {
        return std::visit([](const auto& model) {
            return model.num_steps();
        }, model_);
    }

    /// Crack summary of the held model at its last step.
    [[nodiscard]] mat::CrackReport crack_summary() const noexcept
    {
        return std::visit([](const auto& model) {
            return model.crack_summary();
        }, model_);
    }

    /// Crack-plane sequence of the held model when it has one (XfemLocal), otherwise an empty
    /// list.
    ///
    /// \return a reference valid while the held model lives, or to a static empty list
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

    /// Writes the CSV of the cut-cell volumes of each crack plane when the held model has one
    /// (XfemLocal); the continuum alternatives write nothing.
    ///
    /// \param path  path of the CSV file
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

    /// Number of active crack planes of the held model (XfemLocal), otherwise 0 [-].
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

    /// Identifier of the latest active crack plane of the held model (XfemLocal), otherwise 0.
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

    /// Crack summary of the current trial state when the held model has one (ContinuumLocal),
    /// otherwise crack_summary().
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

    /// Sets the output root of the VTK series when the held model takes one (XfemLocal, which
    /// creates its folder there); the continuum alternatives ignore the call.
    ///
    /// \param root  output root directory
    void set_vtk_root(const std::filesystem::path& root)
    {
        std::visit([&](auto& model) {
            if constexpr (requires { model.set_vtk_root(root); }) {
                model.set_vtk_root(root);
            }
        }, model_);
    }

    /// Sets which crack files the held model writes: all cracks, the visible ones, or both.
    ///
    /// \param mode  crack file selection
    void set_crack_filter(io::vtk::CrackFilter mode) noexcept
    {
        std::visit([&](auto& model) {
            if constexpr (requires { model.set_crack_filter(mode); }) {
                model.set_crack_filter(mode);
            }
        }, model_);
    }

    /// Sets the integration-point arrays that the held model writes to VTK.
    ///
    /// \param profile  field set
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

    /// Sets the configuration of the VTK geometry of the held model: reference, current or both.
    ///
    /// \param frame  placement of the written coordinates
    void set_placement(io::vtk::Placement frame) noexcept
    {
        std::visit([&](auto& model) {
            if constexpr (requires { model.set_placement(frame); }) {
                model.set_placement(frame);
            }
        }, model_);
    }

    /// Turns the volume fields of the VTK output of the held model on or off.
    ///
    /// \param value  false writes no continuum or integration-point fields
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

    /// Writes one VTK snapshot of the held model at once.
    ///
    /// \param time          time written in the VTK series [T or -]
    /// \param step          index that names the files [-]
    /// \param visual_scale  passed on as the third argument of the held model: for XfemLocal the
    ///                      smallest crack opening that counts as visible [L]; the continuum
    ///                      alternatives ignore it
    /// \return the report of the snapshot (ReducedRCManagedXfemLocalVTKSnapshot is VtkReport)
    [[nodiscard]] ReducedRCManagedXfemLocalVTKSnapshot write_vtk(
        double time,
        int step,
        double visual_scale = 0.0)
    {
        return std::visit([&](auto& model) {
            return model.write_vtk(time, step, visual_scale);
        }, model_);
    }

    /// Closes the VTK series files of the held model.
    void finalize()
    {
        std::visit([](auto& model) { model.finalize(); }, model_);
    }
};

}  // namespace fall_n::fe2
