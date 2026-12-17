#ifndef FALL_N_REDUCED_RC_MANAGED_LOCAL_MODEL_REPLAY_HH
#define FALL_N_REDUCED_RC_MANAGED_LOCAL_MODEL_REPLAY_HH

// =============================================================================
//  ReducedRCManagedLocalModelReplay.hh
// =============================================================================
//
//  Managed local-model replay contract for the reduced-RC FE2 validation path.
//
//  A selected multiscale site is not interpreted as "one XFEM model per failed
//  integration point".  It is a managed local boundary-value problem with its
//  own domain, mesh, material states, checkpoint cache and output stream.  The
//  macro structural element only supplies a time-ordered history of generalized
//  kinematics and resultants; the local model receives those fields as imposed
//  boundary data and evolves its own state across pseudo-time.
//
//  This header keeps that protocol independent from PETSc and from the concrete
//  XFEM implementation.  A real adapter can wrap `Model<...>` and NLAnalysis;
//  tests can use a tiny stateful mock while preserving the same semantics.
//
// =============================================================================

#include <algorithm>
#include <functional>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <string_view>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/fe2/history/Sample.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/PatchSpec.hh>
#include "src/validation/ReducedRCMultiscaleReplayPlan.hh"


namespace fall_n {

enum class ReducedRCManagedLocalReplayStatus {
    not_run,
    completed,
    empty_history,
    adapter_initialization_failed,
    local_solve_failed
};

[[nodiscard]] constexpr std::string_view to_string(
    ReducedRCManagedLocalReplayStatus status) noexcept
{
    switch (status) {
        case ReducedRCManagedLocalReplayStatus::not_run:
            return "not_run";
        case ReducedRCManagedLocalReplayStatus::completed:
            return "completed";
        case ReducedRCManagedLocalReplayStatus::empty_history:
            return "empty_history";
        case ReducedRCManagedLocalReplayStatus::adapter_initialization_failed:
            return "adapter_initialization_failed";
        case ReducedRCManagedLocalReplayStatus::local_solve_failed:
            return "local_solve_failed";
    }
    return "unknown_reduced_rc_managed_local_replay_status";
}

}  // namespace fall_n


namespace fall_n {

struct ReducedRCManagedLocalReplaySettings {
    bool stop_on_first_failure{true};
    double default_axial_strain{0.0};
    fe2::history::Seeding material_history_seed_policy{
        fe2::history::Seeding::seed_replay};
    bool build_macro_material_history_packet{true};
    //  Optional observer invoked after every accepted local step with the
    //  sample index, the boundary sample that was imposed, the step result and
    //  the per-sample (unfiltered) upscaled response.  Used by downscaling
    //  audits to trace the return-moment trajectory; empty by default.
    std::function<void(std::size_t,
                       const fe2::SiteSample&,
                       const fe2::PatchReport&,
                       const fe2::UpscalingReport&)> on_accepted_step{};
};

struct ReducedRCManagedLocalReplayResult {
    ReducedRCManagedLocalReplayStatus status{
        ReducedRCManagedLocalReplayStatus::not_run};
    std::size_t site_index{0};
    std::size_t input_sample_count{0};
    std::size_t attempted_step_count{0};
    std::size_t accepted_step_count{0};
    std::size_t model_instance_count{0};
    int total_nonlinear_iterations{0};
    double total_elapsed_seconds{0.0};
    double accumulated_abs_work_mn_mm{0.0};
    double max_damage_indicator{0.0};
    double peak_abs_steel_stress_mpa{0.0};
    fe2::history::Ledger macro_material_history{};
    fe2::UpscalingReport homogenized_response{};
    std::string_view failure_reason{};

    [[nodiscard]] bool completed() const noexcept
    {
        return status == ReducedRCManagedLocalReplayStatus::completed;
    }
};



[[nodiscard]] inline fe2::history::Key
make_reduced_rc_managed_section_history_key(
    const ReducedRCStructuralReplaySample& sample,
    const fe2::PatchSpec& patch) noexcept
{
    fe2::history::Key key{};
    key.site.element_id = sample.site_index;
    key.site.section_point = 0;
    key.role = fe2::history::Role::section;
    key.site_index = patch.site;
    key.xi = sample.z_over_l;
    key.y = 0.0;
    key.z = sample.z_over_l;
    return key;
}

[[nodiscard]] inline fe2::history::Ledger
make_reduced_rc_managed_section_history_packet(
    const std::vector<ReducedRCStructuralReplaySample>& site_history,
    const fe2::PatchSpec& patch,
    fe2::history::Seeding seed_policy =
        fe2::history::Seeding::seed_replay,
    double axial_strain = 0.0)
{
    fe2::history::Ledger packet{};
    packet.direction = fe2::history::Direction::down;
    packet.seeding = seed_policy;
    packet.source = "macro_structural_section_history";
    packet.target = "managed_local_section_boundary_history";
    packet.samples.reserve(site_history.size());

    for (const auto& sample : site_history) {
        auto key = make_reduced_rc_managed_section_history_key(sample, patch);
        Eigen::VectorXd eta(3);
        eta << axial_strain, sample.curvature_y, sample.curvature_z;
        Eigen::VectorXd q(3);
        q << 0.0, sample.moment_y_mn_m, sample.moment_z_mn_m;
        packet.samples.push_back(fe2::history::make_section(
            key, std::move(eta), std::move(q),
            sample.pseudo_time, sample.physical_time));
    }
    return packet;
}

template <ReducedRCManagedLocalModelAdapter Adapter>
[[nodiscard]] ReducedRCManagedLocalReplayResult
run_reduced_rc_managed_local_model_replay(
    const std::vector<ReducedRCStructuralReplaySample>& site_history,
    const fe2::PatchSpec& patch,
    Adapter& adapter,
    ReducedRCManagedLocalReplaySettings settings = {})
{
    ReducedRCManagedLocalReplayResult result{};
    result.site_index = patch.site;
    result.input_sample_count = site_history.size();
    if (settings.build_macro_material_history_packet) {
        result.macro_material_history =
            make_reduced_rc_managed_section_history_packet(
                site_history,
                patch,
                settings.material_history_seed_policy,
                settings.default_axial_strain);
    }

    if (site_history.empty()) {
        result.status = ReducedRCManagedLocalReplayStatus::empty_history;
        result.failure_reason = "no structural samples for managed local model";
        return result;
    }

    if (!adapter.initialize_managed_local_model(patch)) {
        result.status =
            ReducedRCManagedLocalReplayStatus::adapter_initialization_failed;
        result.failure_reason = "managed local model adapter rejected patch";
        return result;
    }
    result.model_instance_count = 1;

    for (std::size_t i = 0; i < site_history.size(); ++i) {
        const auto boundary = make_reduced_rc_managed_local_boundary_sample(
            site_history[i], patch, i, settings.default_axial_strain);
        ++result.attempted_step_count;
        if (!adapter.apply_sample(boundary)) {
            result.status = ReducedRCManagedLocalReplayStatus::local_solve_failed;
            result.failure_reason = "managed local model rejected boundary sample";
            return result;
        }

        const auto step = adapter.solve_sample(boundary);
        if (!step.converged || step.hard_failure) {
            result.status = ReducedRCManagedLocalReplayStatus::local_solve_failed;
            result.failure_reason = step.label;
            if (settings.stop_on_first_failure) {
                return result;
            }
            continue;
        }

        ++result.accepted_step_count;
        if (settings.on_accepted_step) {
            if constexpr (requires { adapter.sample_response(); }) {
                settings.on_accepted_step(
                    i, boundary, step, adapter.sample_response());
            } else {
                settings.on_accepted_step(
                    i, boundary, step, adapter.response());
            }
        }
        result.total_nonlinear_iterations += step.num_iter;
        result.total_elapsed_seconds +=
            std::isfinite(step.elapsed_seconds) ? step.elapsed_seconds : 0.0;
        const double work = std::isfinite(step.macro_work)
            ? step.macro_work
            : site_history[i].work_increment_mn_mm;
        result.accumulated_abs_work_mn_mm += std::abs(work);
        result.max_damage_indicator = std::max(
            result.max_damage_indicator,
            std::clamp(step.macro_damage, 0.0, 1.0));
        result.peak_abs_steel_stress_mpa = std::max(
            result.peak_abs_steel_stress_mpa,
            std::abs(step.macro_steel));
    }

    result.homogenized_response = adapter.response();
    result.status = ReducedRCManagedLocalReplayStatus::completed;
    return result;
}

} // namespace fall_n

#endif // FALL_N_REDUCED_RC_MANAGED_LOCAL_MODEL_REPLAY_HH
