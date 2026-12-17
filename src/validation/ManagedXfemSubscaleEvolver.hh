#ifndef FALL_N_MANAGED_XFEM_SUBSCALE_EVOLVER_HH
#define FALL_N_MANAGED_XFEM_SUBSCALE_EVOLVER_HH

// =============================================================================
//  ManagedXfemSubscaleEvolver.hh
// =============================================================================
//
//  FE2-facing adapter around the managed XFEM local model.  It satisfies the
//  section-local model contract consumed by MultiscaleAnalysis while keeping the
//  local XFEM problem as one persistent, independent Model per promoted macro
//  site.  The macro element supplies two end-section kinematic snapshots; this
//  evolver reduces them to the crack-band station selected by the macro-inferred
//  local-site policy and delegates the actual local solve to
//  ReducedRCManagedXfemLocalModelAdapter.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/analysis/HomogenizedTangentFiniteDifference.hh"
#include "src/analysis/MultiscaleTypes.hh"
#include <fall_n/io/vtk/PvdWriter.hh>
#include "src/reconstruction/FieldTransfer.hh"
#include "src/reconstruction/LocalModelAdapter.hh"
#include <fall_n/mat/CrackRecord.hh>
#include "src/reconstruction/SubModelSolver.hh"
#include "src/validation/ReducedRCManagedXfemLocalModelAdapter.hh"

namespace fall_n::fe2 {

struct TransitionOptions {
    bool enabled{false};
    int min_steps{1};
    int base_steps{2};
    int max_steps{8};
    int min_cuts{4};
    int base_cuts{6};
    int max_cuts{10};
    double strain_scale{2.0e-4};
    double curvature_scale{2.5e-4};
    double shear_scale{2.0e-4};
    double twist_scale{2.0e-4};
    double warn_severity{0.65};
    double max_severity{1.50};
    int hard_iter{10};
    int max_rescues{0};
    double rescue_growth{2.0};
};

struct Transition {
    int num_steps{1};
    int max_cuts{0};
    double severity{0.0};
    bool adaptive{false};
    std::string reason{"fixed"};
};

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

inline void set_top_translation(
    SiteSample& boundary,
    const Eigen::Vector3d& relative_top_translation) noexcept
{
    if (!relative_top_translation.allFinite()) {
        return;
    }
    boundary.tip_drift = relative_top_translation.x();
    boundary.top_translation.x() = relative_top_translation.x();
    boundary.top_translation.y() = relative_top_translation.y();
    boundary.top_translation.z() = relative_top_translation.z();
}

}  // namespace fall_n::fe2::detail

namespace fall_n::fe2 {

[[nodiscard]] inline double increment_severity(
    const Eigen::Vector<double, 6>& delta,
    const TransitionOptions& policy) noexcept
{
    const double strain_scale = std::max(policy.strain_scale, 1.0e-12);
    const double curvature_scale =
        std::max(policy.curvature_scale, 1.0e-12);
    const double shear_scale = std::max(policy.shear_scale, 1.0e-12);
    const double twist_scale = std::max(policy.twist_scale, 1.0e-12);
    return std::max({std::abs(delta[0]) / strain_scale,
                     std::abs(delta[1]) / curvature_scale,
                     std::abs(delta[2]) / curvature_scale,
                     std::abs(delta[3]) / shear_scale,
                     std::abs(delta[4]) / shear_scale,
                     std::abs(delta[5]) / twist_scale});
}

[[nodiscard]] inline Transition
transition_control(
    const TransitionOptions& policy,
    int base_transition_steps,
    int base_max_bisections,
    const Eigen::Vector<double, 6>& control_increment,
    int previous_local_iterations,
    bool previous_local_failed)
{
    const int base_steps = std::max(1, base_transition_steps);
    const int base_bis = std::max(0, base_max_bisections);
    Transition control{
        .num_steps = base_steps,
        .max_cuts = base_bis,
        .severity =
            increment_severity(control_increment, policy),
        .adaptive = policy.enabled,
        .reason = policy.enabled ? "adaptive_base" : "fixed"};
    if (!policy.enabled) {
        return control;
    }

    const int min_steps = std::clamp(policy.min_steps, 1,
                                     std::max(1, policy.max_steps));
    const int max_steps = std::max(min_steps, policy.max_steps);
    const int min_bis = std::clamp(policy.min_cuts, 0,
                                   std::max(0, policy.max_cuts));
    const int max_bis = std::max(min_bis, policy.max_cuts);
    const int nominal_steps =
        std::clamp(policy.base_steps > 0
                       ? policy.base_steps
                       : base_steps,
                   min_steps,
                   max_steps);
    const int nominal_bis =
        std::clamp(policy.base_cuts >= 0 ? policy.base_cuts
                                               : base_bis,
                   min_bis,
                   max_bis);
    control.num_steps = nominal_steps;
    control.max_cuts = nominal_bis;

    if (previous_local_failed) {
        control.num_steps = max_steps;
        control.max_cuts = max_bis;
        control.reason = "previous_local_failure";
        return control;
    }

    const bool solver_pressure =
        policy.hard_iter > 0 &&
        previous_local_iterations >= policy.hard_iter;
    const double warning =
        std::max(0.0, policy.warn_severity);
    const double critical =
        std::max(warning + 1.0e-12, policy.max_severity);

    if (solver_pressure || control.severity >= critical) {
        control.num_steps = max_steps;
        control.max_cuts = max_bis;
        control.reason = solver_pressure
            ? "previous_solver_pressure"
            : "critical_control_increment";
        return control;
    }

    if (control.severity >= warning) {
        const double r =
            std::clamp((control.severity - warning) /
                           (critical - warning),
                       0.0,
                       1.0);
        control.num_steps = std::clamp(
            static_cast<int>(std::lround(nominal_steps +
                                         r * (max_steps - nominal_steps))),
            min_steps,
            max_steps);
        control.max_cuts = std::clamp(
            static_cast<int>(std::lround(nominal_bis +
                                         r * (max_bis - nominal_bis))),
            min_bis,
            max_bis);
        control.reason = "warning_control_increment";
        return control;
    }

    if (control.severity < 0.25 && previous_local_iterations <= 3) {
        control.num_steps = min_steps;
        control.max_cuts = min_bis;
        control.reason = "low_increment_fast_path";
        return control;
    }

    control.reason = "nominal_increment";
    return control;
}

class XfemLocal {
public:
    struct checkpoint_type {
        SectionKinematics face_a{};
        SectionKinematics face_b{};
        SectionState macro_state{};
        SiteSample trial_sample{};
        SiteSample committed_sample{};
        SectionResponse last_response{};
        SectionResponse committed_response{};
        PatchReport last_step{};
        SolveReport last_report{};
        mat::CrackReport last_crack_summary{};
        history::Ledger trial_history{};
        history::Ledger committed_history{};
        std::optional<
            XfemPatch::checkpoint_type>
            adapter{};
        Eigen::Vector<double, 6> committed_control{
            Eigen::Vector<double, 6>::Zero()};
        Transition last_transition{};
        TransitionOptions transitions{};
        bool has_macro_state{false};
        bool has_trial_sample{false};
        bool has_committed_sample{false};
        bool has_trial_history{false};
        bool has_commit_history{false};
        bool has_committed_control{false};
        bool auto_commit{true};
        int num_steps{0};
    };

    XfemLocal(
        std::size_t parent_element_id,
        PatchSpec patch,
        XfemPatchOptions options = {})
        : parent_element_id_{parent_element_id}
        , patch_{std::move(patch)}
        , options_{options}
    {
        if (patch_.site == 0 && parent_element_id_ != 0 &&
            !patch_.inferred_crack &&
            !patch_.vtk_global_placement) {
            patch_.site = parent_element_id_;
        }
    }

    XfemLocal(XfemLocal&&) noexcept =
        default;
    XfemLocal& operator=(
        XfemLocal&&) noexcept = default;
    XfemLocal(const XfemLocal&) = delete;
    XfemLocal& operator=(
        const XfemLocal&) = delete;

    void drive(const SectionKinematics& kin_A,
                           const SectionKinematics& kin_B)
    {
        kin_A_ = kin_A;
        kin_B_ = kin_B;
        has_cached_fd_response_ = false;
    }

    void set_macro_state(const SectionState& state)
    {
        macro_state_ = state;
        has_macro_state_ = true;
        has_cached_fd_response_ = false;
    }

    void set_tangent_mode(TangentMode mode) noexcept
    {
        tangent_mode_ = mode;
    }

    [[nodiscard]] TangentMode tangent_mode()
        const noexcept
    {
        return tangent_mode_;
    }

    void set_fd_tangent(
        FdTangentOptions settings) noexcept
    {
        fd_settings_ = settings;
    }

    void set_transitions(
        TransitionOptions policy) noexcept
    {
        adaptive_transition_policy_ = policy;
    }

    [[nodiscard]] TransitionOptions
    transitions() const noexcept
    {
        return adaptive_transition_policy_;
    }

    [[nodiscard]] const Transition&
    last_transition() const noexcept
    {
        return last_transition_control_;
    }

    void set_vtk_level(io::vtk::OutputLevel profile) noexcept
    {
        vtk_output_profile_ = profile;
        if (adapter_) {
            adapter_->set_vtk_level(profile);
        }
    }

    void set_crack_filter(io::vtk::CrackFilter mode) noexcept
    {
        vtk_crack_filter_mode_ = mode;
        if (adapter_) {
            adapter_->set_crack_filter(mode);
        }
    }

    void set_point_fields(
        io::vtk::FieldSet profile) noexcept
    {
        vtk_gauss_field_profile_ = profile;
        if (adapter_) {
            adapter_->set_point_fields(profile);
        }
    }

    void set_placement(io::vtk::Placement frame) noexcept
    {
        vtk_placement_frame_ = frame;
        if (adapter_) {
            adapter_->set_placement(frame);
        }
    }

    void set_vtk_emit_volume_fields(bool value) noexcept
    {
        vtk_emit_volume_fields_ = value;
        if (adapter_) {
            adapter_->set_vtk_emit_volume_fields(value);
        }
    }

    [[nodiscard]] io::vtk::OutputLevel vtk_level() const noexcept
    {
        return vtk_output_profile_;
    }

    [[nodiscard]] io::vtk::FieldSet
    point_fields() const noexcept
    {
        return vtk_gauss_field_profile_;
    }

    [[nodiscard]] io::vtk::Placement placement() const noexcept
    {
        return vtk_placement_frame_;
    }

    [[nodiscard]] SolveReport solve_step(double time)
    {
        SolveReport result{};
        result.route = has_committed_sample_
            ? SolveRoute::full_step
            : SolveRoute::first_single;
        has_cached_fd_response_ = false;

        if (!ensure_initialized_()) {
            result.converged = false;
            result.failure = FailureCause::function_domain;
            last_result_ = result;
            return result;
        }

        const auto step_start_checkpoint = checkpoint();
        trial_sample_ = make_sample_(time);
        has_trial_sample_ = true;
        const auto trial_control = sample_control_vector_(trial_sample_);
        const auto control_increment = has_committed_sample_
            ? trial_control - sample_control_vector_(committed_sample_)
            : trial_control;
        last_transition_control_ =
            transition_control(
                adaptive_transition_policy_,
                options_.transition_steps,
                options_.max_cuts,
                control_increment,
                last_step_.num_iter,
                !last_result_.converged &&
                    last_result_.failure !=
                        FailureCause::none);
        adapter_->set_transition(
            last_transition_control_.num_steps,
            last_transition_control_.max_cuts);
        const bool boundary_ok =
            adapter_->apply_sample(trial_sample_);
        if (!boundary_ok) {
            result.converged = false;
            result.failure = FailureCause::function_domain;
            last_result_ = result;
            return result;
        }

        auto step =
            adapter_->solve_sample(trial_sample_);
        if ((!step.converged || step.hard_failure) &&
            options_.incremental &&
            adaptive_transition_policy_.max_rescues > 0) {
            const auto failed_transition_control = last_transition_control_;
            const int max_steps = std::max(
                1,
                std::max(adaptive_transition_policy_.max_steps,
                         failed_transition_control.num_steps));
            const int max_bisections = std::max(
                0,
                std::max(adaptive_transition_policy_.max_cuts,
                         failed_transition_control.max_cuts));
            const double rescue_factor = std::max(
                1.0,
                adaptive_transition_policy_.rescue_growth);
            const int attempts =
                std::max(0, adaptive_transition_policy_.max_rescues);
            for (int rescue = 1;
                 rescue <= attempts && (!step.converged || step.hard_failure);
                 ++rescue) {
                restore(step_start_checkpoint);
                if (!ensure_initialized_()) {
                    break;
                }
                trial_sample_ = make_sample_(time);
                has_trial_sample_ = true;
                const int target_steps = static_cast<int>(std::ceil(
                    static_cast<double>(
                        std::max(1,
                                 failed_transition_control.num_steps)) *
                    std::pow(rescue_factor, rescue)));
                last_transition_control_.num_steps =
                    std::clamp(target_steps, 1, max_steps);
                last_transition_control_.max_cuts = max_bisections;
                last_transition_control_.adaptive = true;
                last_transition_control_.reason =
                    std::format("failure_rescue_{}", rescue);
                adapter_->set_transition(
                    last_transition_control_.num_steps,
                    last_transition_control_.max_cuts);
                if (!adapter_->apply_sample(trial_sample_)) {
                    step.converged = false;
                    step.hard_failure = true;
                    step.label =
                        "managed_xfem_failure_rescue_boundary_failed";
                    break;
                }
                step = adapter_->solve_sample(trial_sample_);
            }
        }
        result.converged = step.converged && !step.hard_failure;
        result.failure = result.converged
            ? FailureCause::none
            : FailureCause::newton_diverged;
        result.num_iter =
            static_cast<PetscInt>(std::max(0, step.num_iter));
        result.residual_norm = step.residual_norm;
        result.max_displacement =
            trial_sample_.top_translation.cwiseAbs().maxCoeff();

        last_step_ = step;
        last_response_ = make_section_response_from_upscaling_(
            adapter_->response());
        trial_material_history_ =
            make_section_material_history_packet_(trial_sample_, last_response_);
        has_trial_material_history_ = true;
        const auto crack_state = adapter_->cracks();
        if (crack_state.report.num_cracks > 0 ||
            crack_state.report.fracture_history_available) {
            last_crack_summary_ = crack_state.report;
        } else {
            last_crack_summary_.num_cracked_points =
                step.macro_damage > 0.0 ? 1 : 0;
            last_crack_summary_.num_cracks =
                step.macro_damage > 0.0 ? 1 : 0;
            last_crack_summary_.damage_scalar_available = true;
            last_crack_summary_.max_damage_scalar = step.macro_damage;
            last_crack_summary_.max_opening = 0.0;
        }

        if (result.converged && auto_commit_) {
            commit_trial_state();
        }
        last_result_ = result;
        return result;
    }

    [[nodiscard]] SectionResponse
    response(double width, double height, double h_pert = 1.0e-6)
    {
        auto response = last_response_;
        if (response.status == ResponseStatus::not_ready) {
            response = make_section_response_from_upscaling_(
                adapter_ ? adapter_->response()
                         : UpscalingReport{});
        }
        response.requested = tangent_mode_;

        if (tangent_mode_ == TangentMode::fd_only ||
            tangent_mode_ ==
                TangentMode::
                    checked) {
            const auto control = current_control_vector_();
            auto fd = can_reuse_finite_difference_tangent_(control)
                ? cached_fd_response_
                : finite_difference_tangent_response_(response,
                                                       control,
                                                       h_pert);
            if (!can_reuse_finite_difference_tangent_(control)) {
                cached_fd_response_ = fd;
                cached_fd_control_ = control;
                cached_fd_step_count_ = step_count_;
                has_cached_fd_response_ = true;
            }
            if (tangent_mode_ ==
                TangentMode::fd_only) {
                response.tangent = fd.tangent;
                response.scheme =
                    TangentScheme::adaptive_fd;
                response.condensed_tangent_status =
                    CondensationStatus::forced_fd;
                response.tangent_validation_status =
                    fd.tangent_validation_status;
                response.tangent_validation_relative_gap =
                    fd.tangent_validation_relative_gap;
                response.tangent_validation_max_column_gap =
                    fd.tangent_validation_max_column_gap;
                response.tangent_validation_column_gaps =
                    fd.tangent_validation_column_gaps;
            } else {
                check_tangent(
                    response,
                    fd.tangent,
                    finite_difference_settings_(h_pert));
                if (response.tangent_validation_status ==
                    CheckStatus::rejected) {
                    response.condensed_tangent_status =
                        CondensationStatus::rejected;
                    response.tangent = fd.tangent;
                    response.scheme =
                        TangentScheme::adaptive_fd;
                }
            }
            response.perturbation_sizes = fd.perturbation_sizes;
            response.tangent_column_valid = fd.tangent_column_valid;
            response.tangent_column_central = fd.tangent_column_central;
            response.failed_perturbations = fd.failed_perturbations;
        }
        complete_elastic_section_floor_(response, width, height);
        return response;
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

    void commit() { commit_trial_state(); }
    void revert() { restore(checkpoint()); }

    void commit_trial_state()
    {
        committed_sample_ = trial_sample_;
        committed_response_ = last_response_;
        committed_material_history_ = trial_material_history_;
        committed_control_ = sample_control_vector_(committed_sample_);
        has_committed_sample_ = true;
        has_committed_material_history_ = has_trial_material_history_;
        has_committed_control_ = true;
    }

    void finish_step(double /*time*/)
    {
        if (adapter_ && has_trial_sample_) {
            adapter_->activate_planes(
                trial_sample_);
        }
        ++step_count_;
    }

    void set_auto_commit(bool enabled) noexcept { auto_commit_ = enabled; }

    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return checkpoint_type{
            .face_a = kin_A_,
            .face_b = kin_B_,
            .macro_state = macro_state_,
            .trial_sample = trial_sample_,
            .committed_sample = committed_sample_,
            .last_response = last_response_,
            .committed_response = committed_response_,
            .last_step = last_step_,
            .last_report = last_result_,
            .last_crack_summary = last_crack_summary_,
            .trial_history = trial_material_history_,
            .committed_history = committed_material_history_,
            .adapter =
                adapter_ ? std::optional<
                               XfemPatch::
                                   checkpoint_type>{
                               adapter_->checkpoint()}
                         : std::nullopt,
            .committed_control = committed_control_,
            .last_transition = last_transition_control_,
            .transitions = adaptive_transition_policy_,
            .has_macro_state = has_macro_state_,
            .has_trial_sample = has_trial_sample_,
            .has_committed_sample = has_committed_sample_,
            .has_trial_history = has_trial_material_history_,
            .has_commit_history =
                has_committed_material_history_,
            .has_committed_control = has_committed_control_,
            .auto_commit = auto_commit_,
            .num_steps = step_count_};
    }

    void restore(const checkpoint_type& checkpoint)
    {
        kin_A_ = checkpoint.face_a;
        kin_B_ = checkpoint.face_b;
        macro_state_ = checkpoint.macro_state;
        trial_sample_ = checkpoint.trial_sample;
        committed_sample_ = checkpoint.committed_sample;
        committed_response_ = checkpoint.committed_response;
        last_response_ = checkpoint.last_response;
        last_step_ = checkpoint.last_step;
        last_result_ = checkpoint.last_report;
        last_crack_summary_ = checkpoint.last_crack_summary;
        trial_material_history_ = checkpoint.trial_history;
        committed_material_history_ = checkpoint.committed_history;
        committed_control_ = checkpoint.committed_control;
        last_transition_control_ = checkpoint.last_transition;
        adaptive_transition_policy_ = checkpoint.transitions;
        has_macro_state_ = checkpoint.has_macro_state;
        has_trial_sample_ = checkpoint.has_trial_sample;
        has_committed_sample_ = checkpoint.has_committed_sample;
        has_trial_material_history_ = checkpoint.has_trial_history;
        has_committed_material_history_ =
            checkpoint.has_commit_history;
        has_committed_control_ = checkpoint.has_committed_control;
        auto_commit_ = checkpoint.auto_commit;
        step_count_ = checkpoint.num_steps;
        if (checkpoint.adapter.has_value()) {
            if (!adapter_) {
                adapter_.emplace(options_);
            }
            adapter_->set_vtk_level(vtk_output_profile_);
            adapter_->set_crack_filter(vtk_crack_filter_mode_);
            adapter_->set_point_fields(vtk_gauss_field_profile_);
            adapter_->set_placement(vtk_placement_frame_);
            adapter_->set_vtk_emit_volume_fields(vtk_emit_volume_fields_);
            adapter_->set_automatic_crack_plane_activation_during_solve(
                false);
            adapter_->restore(*checkpoint.adapter);
            adapter_->set_automatic_crack_plane_activation_during_solve(
                false);
            initialized_ = checkpoint.adapter->initialized;
        } else {
            adapter_.reset();
            initialized_ = false;
        }
        has_cached_fd_response_ = false;
        if (!checkpoint.adapter.has_value() &&
            (has_trial_sample_ || has_committed_sample_) &&
            ensure_initialized_()) {
            const auto& sample =
                has_trial_sample_ ? trial_sample_ : committed_sample_;
            (void)adapter_->apply_sample(sample);
            (void)adapter_->solve_sample(sample);
        }
    }

    [[nodiscard]] std::size_t element_id() const noexcept
    {
        return parent_element_id_;
    }

    [[nodiscard]] int num_steps() const noexcept { return step_count_; }

    [[nodiscard]] mat::CrackReport crack_summary() const noexcept
    {
        return last_crack_summary_;
    }

    [[nodiscard]] const std::vector<
        PlaneRecord>&
    plane_records() const noexcept
    {
        static const std::vector<
            PlaneRecord> empty{};
        return adapter_ ? adapter_->plane_records() : empty;
    }

    void write_plane_records(
        const std::filesystem::path& path) const
    {
        if (adapter_) {
            adapter_->write_plane_records(path);
        }
    }

    void write_cell_volumes(
        const std::filesystem::path& path) const
    {
        if (adapter_) {
            adapter_->write_cell_volumes(path);
        }
    }

    [[nodiscard]] std::size_t num_active_planes() const noexcept
    {
        return adapter_ ? adapter_->num_active_planes() : 0;
    }

    [[nodiscard]] int last_plane_id() const noexcept
    {
        return adapter_ ? adapter_->last_plane_id() : 0;
    }

    [[nodiscard]] const SolveReport& last_report() const noexcept
    {
        return last_result_;
    }

    [[nodiscard]] const SiteSample&
    last_sample() const noexcept
    {
        return trial_sample_;
    }

    [[nodiscard]] const SiteSample&
    committed_sample() const noexcept
    {
        return committed_sample_;
    }

    [[nodiscard]] const SectionResponse&
    last_response() const noexcept
    {
        return last_response_;
    }

    [[nodiscard]] bool has_committed_sample() const noexcept
    {
        return has_committed_sample_;
    }

    [[nodiscard]] const PatchSpec& patch() const noexcept
    {
        return patch_;
    }

    [[nodiscard]] const history::Ledger&
    trial_history() const noexcept
    {
        return trial_material_history_;
    }

    [[nodiscard]] const history::Ledger&
    committed_history() const noexcept
    {
        return committed_material_history_;
    }

    void set_vtk_root(const std::filesystem::path& output_root)
    {
        vtk_output_dir_ =
            output_root /
            std::format("site_{:05}_element_{:05}",
                        patch_.site,
                        parent_element_id_);
        std::filesystem::create_directories(vtk_output_dir_);
        pvd_mesh_.emplace(
            (vtk_output_dir_ / "managed_xfem_mesh").string());
        pvd_gauss_.emplace(
            (vtk_output_dir_ / "managed_xfem_gauss").string());
        pvd_cracks_.emplace(
            (vtk_output_dir_ / "managed_xfem_cracks").string());
        pvd_rebar_.emplace(
            (vtk_output_dir_ / "managed_xfem_rebar_tubes").string());
        vtk_output_configured_ = true;
    }

    [[nodiscard]] ReducedRCManagedXfemLocalVTKSnapshot write_vtk(
        double time,
        int step_count,
        double min_abs_crack_opening = 0.0)
    {
        ReducedRCManagedXfemLocalVTKSnapshot snapshot{};
        if (!vtk_output_configured_) {
            snapshot.status = "managed_xfem_vtk_output_not_configured";
            return snapshot;
        }
        if (!ensure_initialized_()) {
            snapshot.status = "managed_xfem_model_not_initialized";
            return snapshot;
        }

        snapshot = adapter_->write_vtk(
            vtk_output_dir_,
            time,
            step_count,
            min_abs_crack_opening);
        if (snapshot.written) {
            if (pvd_mesh_) {
                pvd_mesh_->add(time, snapshot.mesh_path);
            }
            if (pvd_gauss_ && !snapshot.gauss_path.empty()) {
                pvd_gauss_->add(time, snapshot.gauss_path);
            }
            if (pvd_cracks_ && !snapshot.cracks_path.empty()) {
                pvd_cracks_->add(time, snapshot.cracks_path);
            }
            if (pvd_cracks_ && !snapshot.cracks_visible_path.empty()) {
                pvd_cracks_->add(time,
                                          snapshot.cracks_visible_path);
            }
            if (pvd_rebar_ && !snapshot.rebar_tubes_path.empty()) {
                pvd_rebar_->add(time, snapshot.rebar_tubes_path);
            }
            if (pvd_rebar_ && !snapshot.rebar_path.empty()) {
                pvd_rebar_->add(time, snapshot.rebar_path);
            }
            if (pvd_rebar_ && !snapshot.current_rebar_tubes_path.empty()) {
                pvd_rebar_->add(
                    time,
                    snapshot.current_rebar_tubes_path);
            }
            if (pvd_rebar_ && !snapshot.current_rebar_path.empty()) {
                pvd_rebar_->add(
                    time,
                    snapshot.current_rebar_path);
            }
            write_vtk_collections_();
        }
        return snapshot;
    }

    [[nodiscard]] const std::filesystem::path& vtk_dir() const noexcept
    {
        return vtk_output_dir_;
    }

    void finalize() noexcept
    {
        write_vtk_collections_();
    }

    [[nodiscard]] static constexpr LocalModelTaxonomy local_model_taxonomy()
        noexcept
    {
        return {
            .discretization_kind =
                LocalModelDiscretizationKind::xfem_enriched_continuum,
            .fracture_representation_kind =
                LocalFractureRepresentationKind::strong_discontinuity_enrichment,
            .reinforcement_representation_kind =
                LocalReinforcementRepresentationKind::embedded_truss_line,
            .maturity_kind = LocalModelMaturityKind::promoted_baseline,
            .supports_discrete_crack_geometry = true,
            .requires_enriched_dofs = true,
            .requires_skeleton_trace_unknowns = false,
            .suitable_for_future_multiscale_local_model = true,
            .notes = "Managed XFEM local model promoted for seismic FE2."};
    }

private:
    [[nodiscard]] bool ensure_initialized_()
    {
        if (initialized_ && adapter_) {
            return true;
        }
        adapter_.emplace(options_);
        adapter_->set_vtk_level(vtk_output_profile_);
        adapter_->set_crack_filter(vtk_crack_filter_mode_);
        adapter_->set_point_fields(vtk_gauss_field_profile_);
        adapter_->set_placement(vtk_placement_frame_);
        adapter_->set_vtk_emit_volume_fields(vtk_emit_volume_fields_);
        adapter_->set_automatic_crack_plane_activation_during_solve(false);
        initialized_ = adapter_->initialize_managed_local_model(patch_);
        return initialized_;
    }

    void write_vtk_collections_() noexcept
    {
        try {
            if (pvd_mesh_) {
                pvd_mesh_->write();
            }
            if (pvd_gauss_) {
                pvd_gauss_->write();
            }
            if (pvd_cracks_) {
                pvd_cracks_->write();
            }
            if (pvd_rebar_) {
                pvd_rebar_->write();
            }
        } catch (...) {
            // Visualization must never invalidate a converged FE2 state.
        }
    }

    [[nodiscard]] static double lerp_(double a, double b, double z) noexcept
    {
        return (1.0 - z) * a + z * b;
    }

    [[nodiscard]] SiteSample
    make_sample_(double time) const
    {
        return make_sample_from_control_(time, current_control_vector_());
    }

    [[nodiscard]] Eigen::Vector<double, 6> current_control_vector_() const
    {
        const double z = std::clamp(patch_.crack_z_over_l, 0.0, 1.0);
        Eigen::Vector<double, 6> control = Eigen::Vector<double, 6>::Zero();
        control[0] = lerp_(kin_A_.eps_0, kin_B_.eps_0, z);
        control[1] = lerp_(kin_A_.kappa_y, kin_B_.kappa_y, z);
        control[2] = lerp_(kin_A_.kappa_z, kin_B_.kappa_z, z);
        control[3] = lerp_(kin_A_.gamma_y, kin_B_.gamma_y, z);
        control[4] = lerp_(kin_A_.gamma_z, kin_B_.gamma_z, z);
        control[5] = lerp_(kin_A_.twist, kin_B_.twist, z);
        if (has_macro_state_ && macro_state_.strain.allFinite()) {
            // The macro bridge is the authoritative generalized state in the
            // two-way path.  The endpoint kinematics remain available for the
            // affine boundary reconstruction, but the tangent audit must be
            // centered at the actual section state injected into the local.
            control = macro_state_.strain;
        }
        return control;
    }

    [[nodiscard]] SiteSample
    make_sample_from_control_(double time,
                              const Eigen::Vector<double, 6>& control) const
    {
        const double z = std::clamp(patch_.crack_z_over_l, 0.0, 1.0);
        ReducedRCStructuralReplaySample sample{};
        sample.site_index = patch_.site;
        sample.pseudo_time = time;
        sample.physical_time = time;
        sample.z_over_l = z;
        const double axial_strain = control[0];
        sample.curvature_y = control[1];
        sample.curvature_z = control[2];
        if (has_macro_state_) {
            sample.moment_y_mn_m = macro_state_.forces[1];
            sample.moment_z_mn_m = macro_state_.forces[2];
            sample.base_shear_mn =
                std::hypot(macro_state_.forces[3], macro_state_.forces[4]);
        }
        sample.damage_indicator =
            std::min(1.0, std::max(std::abs(sample.curvature_y),
                                   std::abs(sample.curvature_z)) / 0.010);
        const auto relative_top_translation =
            macro_relative_top_translation_local_();
        if (relative_top_translation.allFinite()) {
            sample.drift_mm = 1000.0 * relative_top_translation.x();
        }
        auto boundary = make_reduced_rc_managed_local_boundary_sample(
            sample, patch_, static_cast<std::size_t>(step_count_),
            axial_strain);
        detail::set_top_translation(boundary,
                                              relative_top_translation);
        return boundary;
    }

    [[nodiscard]] Eigen::Vector3d macro_relative_top_translation_local_()
        const noexcept
    {
        Eigen::Matrix3d local_to_global = Eigen::Matrix3d::Identity();
        if (patch_.vtk_global_placement) {
            for (int r = 0; r < 3; ++r) {
                local_to_global(r, 0) =
                    patch_.vtk_e_x[static_cast<std::size_t>(r)];
                local_to_global(r, 1) =
                    patch_.vtk_e_y[static_cast<std::size_t>(r)];
                local_to_global(r, 2) =
                    patch_.vtk_e_z[static_cast<std::size_t>(r)];
            }
        }

        const Eigen::Vector3d u_A_global =
            kin_A_.R.transpose() * kin_A_.u_local;
        const Eigen::Vector3d u_B_global =
            kin_B_.R.transpose() * kin_B_.u_local;
        return local_to_global.transpose() * (u_B_global - u_A_global);
    }

    [[nodiscard]] static Eigen::Vector<double, 6> sample_control_vector_(
        const SiteSample& sample) noexcept
    {
        Eigen::Vector<double, 6> control = Eigen::Vector<double, 6>::Zero();
        control[0] = sample.axial_strain;
        control[1] = sample.curvature_y;
        control[2] = sample.curvature_z;
        return control;
    }

    [[nodiscard]] FdTangentOptions
    finite_difference_settings_(double h_pert) const noexcept
    {
        auto settings = fd_settings_;
        if (h_pert > 0.0 && std::isfinite(h_pert)) {
            settings.min_h =
                std::max(settings.min_h, h_pert);
        }
        return settings;
    }

    [[nodiscard]] SectionResponse evaluate_response_at_control_(
        double time,
        const Eigen::Vector<double, 6>& control)
    {
        SectionResponse response{};
        if (has_macro_state_) {
            macro_state_.strain = control;
        }
        trial_sample_ = make_sample_from_control_(time, control);
        has_trial_sample_ = true;
        if (!ensure_initialized_() ||
            !adapter_->apply_sample(trial_sample_)) {
            response.status = ResponseStatus::solve_failed;
            return response;
        }
        const auto step =
            adapter_->solve_sample(trial_sample_);
        response = make_section_response_from_upscaling_(
            adapter_->response());
        if (!step.converged || step.hard_failure) {
            response.status = ResponseStatus::solve_failed;
        }
        return response;
    }

    [[nodiscard]] bool can_reuse_finite_difference_tangent_(
        const Eigen::Vector<double, 6>& control) const noexcept
    {
        if (!has_cached_fd_response_) {
            return false;
        }
        if (cached_fd_step_count_ != step_count_) {
            return false;
        }
        const auto settings = finite_difference_settings_(0.0);
        const double denom = std::max({1.0,
                                       cached_fd_control_.norm(),
                                       control.norm()});
        const double gap = (control - cached_fd_control_).norm() / denom;
        return gap <= settings.reuse_rtol;
    }

    [[nodiscard]] SectionResponse finite_difference_tangent_response_(
        const SectionResponse& base,
        const Eigen::Vector<double, 6>& q0,
        double h_pert)
    {
        auto fd = base;
        fd.tangent.setZero();
        fd.scheme = TangentScheme::adaptive_fd;
        fd.requested = tangent_mode_;
        fd.condensed_tangent_status =
            CondensationStatus::forced_fd;
        fd.tangent_validation_status = CheckStatus::accepted;

        const auto settings = finite_difference_settings_(h_pert);
        const auto perturbations =
            select_fd_step(q0, settings);
        fd.perturbation_sizes = perturbations;

        const auto base_checkpoint = checkpoint();
        const double time = has_trial_sample_
            ? trial_sample_.physical_time
            : static_cast<double>(step_count_);
        const auto f0 = base.forces;

        // The present managed XFEM boundary map controls axial strain and the
        // two bending curvatures directly.  Shear/twist remain explicit audit
        // gaps and are completed by the elastic floor after this routine.
        constexpr int supported_controls = 3;
        for (int j = 0; j < supported_controls; ++j) {
            const double h = perturbations[static_cast<std::size_t>(j)];
            Eigen::Vector<double, 6> qp = q0;
            qp[j] += h;

            restore(base_checkpoint);
            const auto plus = evaluate_response_at_control_(time, qp);
            if (plus.status == ResponseStatus::solve_failed) {
                ++fd.failed_perturbations;
                continue;
            }

            bool used_central = false;
            Eigen::Vector<double, 6> column =
                (plus.forces - f0) / h;
            if (settings.scheme == FdScheme::central) {
                Eigen::Vector<double, 6> qm = q0;
                qm[j] -= h;
                restore(base_checkpoint);
                const auto minus = evaluate_response_at_control_(time, qm);
                if (minus.status != ResponseStatus::solve_failed) {
                    column = (plus.forces - minus.forces) / (2.0 * h);
                    used_central = true;
                }
            }

            fd.tangent.col(j) = column;
            fd.tangent_column_valid[static_cast<std::size_t>(j)] = true;
            fd.tangent_column_central[static_cast<std::size_t>(j)] =
                used_central;
        }

        restore(base_checkpoint);
        check_tangent(fd, fd.tangent, settings);
        refresh_spectrum(fd);
        return fd;
    }

    [[nodiscard]] SectionResponse
    make_section_response_from_upscaling_(const UpscalingReport& up) const
    {
        SectionResponse response{};
        response.site.element_id = parent_element_id_;
        response.site.section_point = 0;
        response.status = up.converged ? ResponseStatus::ok
                                       : ResponseStatus::not_ready;
        response.homogenization = Homogenization::reaction;
        response.scheme = TangentScheme::unknown;
        response.condensed_tangent_status =
            CondensationStatus::not_attempted;
        response.consistent = true;

        const auto copy_vec = [](const Eigen::VectorXd& src,
                                 Eigen::Vector<double, 6>& dst) {
            const auto n = std::min<std::size_t>(
                6, static_cast<std::size_t>(src.size()));
            for (std::size_t i = 0; i < n; ++i) {
                dst[static_cast<Eigen::Index>(i)] = src[static_cast<Eigen::Index>(i)];
            }
        };
        copy_vec(up.resultants, response.forces);
        copy_vec(up.strain_ref, response.strain_ref);

        const auto rows = std::min<std::size_t>(
            6, static_cast<std::size_t>(up.tangent.rows()));
        const auto cols = std::min<std::size_t>(
            6, static_cast<std::size_t>(up.tangent.cols()));
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                response.tangent(static_cast<Eigen::Index>(i),
                                 static_cast<Eigen::Index>(j)) =
                    up.tangent(static_cast<Eigen::Index>(i),
                             static_cast<Eigen::Index>(j));
            }
        }
        refresh_spectrum(response);
        return response;
    }

    [[nodiscard]] history::Ledger
    make_section_material_history_packet_(
        const SiteSample& sample,
        const SectionResponse& response) const
    {
        history::Ledger packet = committed_material_history_;
        if (packet.samples.empty()) {
            packet.direction = history::Direction::down;
            packet.seeding =
                history::Seeding::seed_replay;
            packet.source = "macro_structural_section_state";
            packet.target = "managed_xfem_local_section_state";
        }

        history::Key key{};
        key.site.element_id = parent_element_id_;
        key.site.section_point = response.site.section_point;
        key.role = history::Role::section;
        key.site_index = patch_.site;
        key.xi = sample.z_over_l;
        key.y = 0.0;
        key.z = sample.z_over_l;

        Eigen::VectorXd eta(6);
        eta << sample.axial_strain,
               sample.curvature_y,
               sample.curvature_z,
               0.0,
               0.0,
               0.0;
        Eigen::VectorXd q(6);
        for (int i = 0; i < 6; ++i) {
            q[i] = response.forces[i];
        }
        packet.samples.push_back(
            history::make_section(
                key,
                std::move(eta),
                std::move(q),
                sample.time,
                sample.physical_time));
        return packet;
    }

    void complete_elastic_section_floor_(SectionResponse& response,
                                         double width,
                                         double height) const
    {
        const double E = options_.concrete_elastic_modulus_mpa;
        const double nu = options_.nu;
        const double G = E / (2.0 * (1.0 + nu));
        const double area = width * height;
        constexpr double kappa_s = 5.0 / 6.0;
        const double Iy = height * width * width * width / 12.0;
        const double Iz = width * height * height * height / 12.0;
        response.tangent(0, 0) =
            response.tangent(0, 0) != 0.0 ? response.tangent(0, 0)
                                          : E * area;
        response.tangent(1, 1) =
            response.tangent(1, 1) != 0.0 ? response.tangent(1, 1)
                                          : E * Iy;
        response.tangent(2, 2) =
            response.tangent(2, 2) != 0.0 ? response.tangent(2, 2)
                                          : E * Iz;
        response.tangent(3, 3) = kappa_s * G * area;
        response.tangent(4, 4) = kappa_s * G * area;
        response.tangent(5, 5) = G * (Iy + Iz);
        refresh_spectrum(response);
    }

    std::size_t parent_element_id_{0};
    PatchSpec patch_{};
    XfemPatchOptions options_{};
    std::optional<XfemPatch> adapter_{};
    SectionKinematics kin_A_{};
    SectionKinematics kin_B_{};
    SectionState macro_state_{};
    SiteSample trial_sample_{};
    SiteSample committed_sample_{};
    SectionResponse last_response_{};
    SectionResponse committed_response_{};
    PatchReport last_step_{};
    SolveReport last_result_{};
    mat::CrackReport last_crack_summary_{};
    bool initialized_{false};
    bool has_macro_state_{false};
    bool has_trial_sample_{false};
    bool has_committed_sample_{false};
    bool has_trial_material_history_{false};
    bool has_committed_material_history_{false};
    bool auto_commit_{true};
    TangentMode tangent_mode_{
        TangentMode::condensed};
    FdTangentOptions fd_settings_{};
    Eigen::Vector<double, 6> cached_fd_control_{
        Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> committed_control_{
        Eigen::Vector<double, 6>::Zero()};
    SectionResponse cached_fd_response_{};
    int cached_fd_step_count_{-1};
    bool has_cached_fd_response_{false};
    history::Ledger trial_material_history_{};
    history::Ledger committed_material_history_{};
    TransitionOptions adaptive_transition_policy_{};
    Transition last_transition_control_{};
    int step_count_{0};
    bool has_committed_control_{false};
    bool vtk_output_configured_{false};
    io::vtk::OutputLevel vtk_output_profile_{io::vtk::OutputLevel::full};
    io::vtk::CrackFilter vtk_crack_filter_mode_{
        io::vtk::CrackFilter::both};
    io::vtk::FieldSet vtk_gauss_field_profile_{
        io::vtk::FieldSet::full};
    io::vtk::Placement vtk_placement_frame_{
        io::vtk::Placement::reference};
    bool vtk_emit_volume_fields_{true};
    std::filesystem::path vtk_output_dir_{};
    std::optional<io::vtk::PvdWriter> pvd_mesh_{};
    std::optional<io::vtk::PvdWriter> pvd_gauss_{};
    std::optional<io::vtk::PvdWriter> pvd_cracks_{};
    std::optional<io::vtk::PvdWriter> pvd_rebar_{};
};

static_assert(LocalModel<XfemLocal>);

}  // namespace fall_n::fe2

#endif // FALL_N_MANAGED_XFEM_SUBSCALE_EVOLVER_HH
