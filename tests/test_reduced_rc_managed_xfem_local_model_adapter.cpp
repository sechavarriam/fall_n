// Tests for the managed XFEM local model adapter of the reduced RC column: signs, replay, mesh bias and crack planes.

#include "src/validation/ReducedRCManagedLocalModelReplay.hh"
#include "src/validation/ReducedRCManagedXfemLocalModelAdapter.hh"

#include <petsc.h>

#include "doctest.h"

#include <cmath>
#include <filesystem>
#include <vector>

namespace {

fall_n::fe2::ReducedRCManagedLocalPatchSpec make_patch()
{
    fall_n::fe2::ReducedRCManagedLocalPatchSpec patch{};
    patch.site_index = 2;
    patch.z_over_l = 0.12;
    patch.characteristic_length_m = 0.10;
    patch.section_width_m = 0.20;
    patch.section_depth_m = 0.20;
    patch.nx = 1;
    patch.ny = 1;
    patch.nz = 2;
    return patch;
}

// Three macro samples with linearly growing drift, curvature and resultants.
std::vector<fall_n::ReducedRCStructuralReplaySample> make_history(
    const fall_n::fe2::ReducedRCManagedLocalPatchSpec& patch)
{
    std::vector<fall_n::ReducedRCStructuralReplaySample> history(3);
    for (std::size_t i = 0; i < history.size(); ++i) {
        auto& sample = history[i];
        sample.site_index = patch.site_index;
        sample.pseudo_time = static_cast<double>(i);
        sample.physical_time = static_cast<double>(i);
        sample.z_over_l = patch.z_over_l;
        sample.drift_mm = static_cast<double>(i);
        sample.curvature_y = 0.004 * static_cast<double>(i);
        sample.moment_y_mn_m = 0.10 * static_cast<double>(i);
        sample.base_shear_mn = 0.01 * static_cast<double>(i);
        sample.steel_stress_mpa = 100.0 * static_cast<double>(i);
        sample.damage_indicator = 0.05 * static_cast<double>(i);
        sample.work_increment_mn_mm = 0.20 * static_cast<double>(i);
    }
    return history;
}

} // namespace

TEST_CASE("prism axes preserve the beam-section curvature signs") {
    const double eps =
        fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter::
            prism_section_axial_strain_from_beam_generalized(
                0.001, 0.010, -0.004, 0.25, -0.10);
    CHECK(std::abs(eps - 0.0039) < 1.0e-14);

    // A positive beam kappa_y extends the positive prism-x fibres.
    const double u_plus =
        fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter::
            prism_top_axial_displacement_from_beam_generalized(
                0.002, 3.0, 0.010, 0.0, 0.25, 0.0);
    const double u_minus =
        fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter::
            prism_top_axial_displacement_from_beam_generalized(
                0.002, 3.0, 0.010, 0.0, -0.25, 0.0);
    CHECK(u_plus > u_minus);
}

TEST_CASE("local curvature sign probe") {
    const auto patch = make_patch();
    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter;
    const bool initialized = adapter.initialize_managed_local_model(patch);
    fall_n::fe2::ReducedRCManagedLocalBoundarySample sample{};
    sample.site_index = patch.site_index;
    sample.sample_index = 1;
    sample.pseudo_time = 0.01;
    sample.physical_time = 0.01;
    sample.z_over_l = patch.crack_z_over_l;
    sample.curvature_y = 1.0e-5;
    sample.imposed_top_translation_m =
        Eigen::Vector3d{0.0, 0.0, 0.0};

    const bool boundary_ok =
        initialized && adapter.apply_macro_boundary_sample(sample);
    const auto step = boundary_ok
        ? adapter.solve_current_pseudo_time_step(sample)
        : fall_n::fe2::ReducedRCManagedLocalStepResult{};
    const auto response = adapter.homogenized_section_response();

    // The probe converges and exports a moment response.
    CHECK((initialized && boundary_ok && step.converged));
    CHECK((response.is_valid() && response.resultants.size() > 1));
    // Positive kappa_y gives a positive homogenized M_y and flexural secant stiffness.
    CHECK((response.resultants.size() > 1 && response.resultants(1) > 0.0));
    CHECK((response.tangent.rows() > 1 && response.tangent.cols() > 1 &&
           response.tangent(1, 1) > 0.0));
}

TEST_CASE("local replay keeps one persistent model") {
    const auto patch = make_patch();
    const auto history = make_history(patch);
    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter;
    const auto replay = fall_n::run_reduced_rc_managed_local_model_replay(
        history,
        patch,
        adapter);

    CHECK(replay.completed());
    // One persistent local model, initialized exactly once.
    CHECK(replay.model_instance_count == 1);
    CHECK(adapter.initialization_count() == 1);
    // The patch owns an independent 1x1x2 Hex8 mesh.
    CHECK(adapter.node_count() == 12);
    CHECK(adapter.element_count() == 2);
    // Every macro pseudo-time sample is advanced.
    CHECK(replay.accepted_step_count == history.size());
    CHECK(replay.total_nonlinear_iterations >= 0);
    CHECK(replay.homogenized_response.is_valid());
    // The homogenized response records local convergence.
    CHECK(replay.homogenized_response.converged);
    // The final macro drift arrives in metres and the curvature as a top rotation.
    CHECK(std::abs(adapter.last_boundary_sample().tip_drift_m - 0.002) <
          1.0e-14);
    CHECK(std::abs(adapter.last_boundary_sample().imposed_rotation_y_rad -
                   0.0008) < 1.0e-14);
}

TEST_CASE("grid-aligned default crack planes are nudged off the grid") {
    fall_n::fe2::ReducedRCManagedLocalPatchSpec aligned_patch = make_patch();
    aligned_patch.nz = 10;
    aligned_patch.characteristic_length_m = 0.30;

    std::vector<fall_n::ReducedRCStructuralReplaySample> aligned_history(1);
    aligned_history[0].site_index = aligned_patch.site_index;
    aligned_history[0].z_over_l = aligned_patch.z_over_l;
    aligned_history[0].drift_mm = 2.0;
    aligned_history[0].curvature_y = 0.002;
    aligned_history[0].moment_y_mn_m = 0.01;
    aligned_history[0].base_shear_mn = 0.002;

    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter aligned_adapter;
    const auto aligned_replay =
        fall_n::run_reduced_rc_managed_local_model_replay(
            aligned_history,
            aligned_patch,
            aligned_adapter);

    CHECK(aligned_replay.completed());
    // The guard keeps the local solve regular.
    CHECK(aligned_replay.homogenized_response.converged);
}

TEST_CASE("macro-inferred crack position and both-end bias") {
    fall_n::fe2::ReducedRCManagedLocalPatchSpec biased_patch = make_patch();
    biased_patch.nz = 6;
    biased_patch.characteristic_length_m = 0.60;
    biased_patch.crack_z_over_l = 0.18;
    biased_patch.longitudinal_bias_power = 2.0;
    biased_patch.longitudinal_bias_location =
        fall_n::ReducedRCLocalLongitudinalBiasLocation::both_ends;

    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter;
    const bool ok = adapter.initialize_managed_local_model(biased_patch);

    CHECK(ok);
    CHECK(adapter.effective_longitudinal_bias_location() ==
          fall_n::ReducedRCLocalLongitudinalBiasLocation::both_ends);
    // The crack bias is the default mesh bias.
    CHECK(adapter.effective_mesh_refinement_location() ==
          fall_n::ReducedRCLocalLongitudinalBiasLocation::both_ends);
    CHECK(std::abs(adapter.effective_longitudinal_bias_power() - 2.0) <
          1.0e-14);
    CHECK(std::abs(adapter.effective_crack_z_over_l() - 0.18) <
          1.0e-12);
    const auto* grid = adapter.prismatic_grid();
    CHECK(grid != nullptr);
    if (grid != nullptr && grid->z_coordinates.size() >= 5) {
        // Both-end bias refines the fixed-end and loaded-end sides of the patch.
        const auto& z = grid->z_coordinates;
        const double first = z[1] - z[0];
        const double middle = z[z.size() / 2] - z[z.size() / 2 - 1];
        const double last = z.back() - z[z.size() - 2];
        CHECK(first < middle);
        CHECK(last < middle);
    }
}

TEST_CASE("mesh refinement bias independent of the crack site") {
    fall_n::fe2::ReducedRCManagedLocalPatchSpec refined_patch = make_patch();
    refined_patch.nz = 6;
    refined_patch.characteristic_length_m = 0.60;
    refined_patch.crack_z_over_l = 0.10;
    refined_patch.longitudinal_bias_location =
        fall_n::ReducedRCLocalLongitudinalBiasLocation::fixed_end;
    refined_patch.mesh_refinement_location =
        fall_n::ReducedRCLocalLongitudinalBiasLocation::both_ends;
    refined_patch.mesh_refinement_location_explicit = true;

    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter;
    const bool ok = adapter.initialize_managed_local_model(refined_patch);

    CHECK(ok);
    // The crack-side label is kept and the explicit mesh refinement is stored.
    CHECK(adapter.effective_longitudinal_bias_location() ==
          fall_n::ReducedRCLocalLongitudinalBiasLocation::fixed_end);
    CHECK(adapter.effective_mesh_refinement_location() ==
          fall_n::ReducedRCLocalLongitudinalBiasLocation::both_ends);
    const auto* grid = adapter.prismatic_grid();
    CHECK(grid != nullptr);
    if (grid != nullptr && grid->z_coordinates.size() >= 5) {
        // The refinement resolves the fixed-end and loaded-end sides.
        const auto& z = grid->z_coordinates;
        const double first = z[1] - z[0];
        const double middle = z[z.size() / 2] - z[z.size() / 2 - 1];
        const double last = z.back() - z[z.size() - 2];
        CHECK(first < middle);
        CHECK(last < middle);
    }
}

TEST_CASE("prescribed arbitrary crack planes") {
    fall_n::fe2::ReducedRCManagedLocalPatchSpec prescribed_patch = make_patch();
    prescribed_patch.nz = 3;
    prescribed_patch.characteristic_length_m = 0.30;
    prescribed_patch.xfem_multiplane_mode =
        fall_n::fe2::ReducedRCManagedLocalMultiplaneMode::prescribed;
    prescribed_patch.crack_planes.push_back(
        fall_n::fe2::ReducedRCManagedLocalCrackPlaneSpec{
            .point = {0.0, 0.0, 0.11},
            .normal = {0.20, 0.35, 1.0},
            .plane_id = 10,
            .sequence_id = 2,
            .source =
                fall_n::ReducedRCManagedLocalCrackPlaneSource::prescribed,
            .activation_step = 4,
            .activation_time = 0.125,
            .criterion_value = 0.0,
            .active = true});

    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter;
    const bool ok =
        adapter.initialize_managed_local_model(prescribed_patch);

    CHECK(ok);
    // The active plane is counted and keeps its id and sequence metadata.
    CHECK(adapter.active_crack_plane_count() == 1);
    CHECK(adapter.last_active_crack_plane_id() == 10);
    const auto& records = adapter.crack_plane_sequence_records();
    CHECK((!records.empty() && records.front().plane_id == 10 &&
           records.front().sequence_id == 2 &&
           records.front().source ==
               fall_n::ReducedRCManagedLocalCrackPlaneSource::
                   prescribed));
}

TEST_CASE("hybrid mode activates an automatic plane after an accepted step") {
    fall_n::fe2::ReducedRCManagedLocalPatchSpec hybrid_patch = make_patch();
    hybrid_patch.nz = 3;
    hybrid_patch.characteristic_length_m = 0.30;
    hybrid_patch.xfem_multiplane_mode =
        fall_n::fe2::ReducedRCManagedLocalMultiplaneMode::hybrid;
    hybrid_patch.xfem_auto_plane_max_count = 1;
    hybrid_patch.xfem_auto_plane_onset_multiplier = 0.0;
    hybrid_patch.xfem_auto_plane_min_angle_deg = 5.0;
    hybrid_patch.xfem_auto_plane_min_spacing_factor = 0.0;
    hybrid_patch.crack_planes.push_back(
        fall_n::fe2::ReducedRCManagedLocalCrackPlaneSpec{
            .point = {0.0, 0.0, 0.08},
            .normal = {1.0, 0.0, 0.0},
            .plane_id = 10,
            .sequence_id = 2,
            .source =
                fall_n::ReducedRCManagedLocalCrackPlaneSource::prescribed,
            .active = true});

    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter;
    const bool initialized =
        adapter.initialize_managed_local_model(hybrid_patch);
    fall_n::fe2::ReducedRCManagedLocalBoundarySample sample{};
    sample.site_index = hybrid_patch.site_index;
    sample.sample_index = 12;
    sample.pseudo_time = 0.20;
    sample.physical_time = 0.20;
    sample.z_over_l = hybrid_patch.crack_z_over_l;
    sample.imposed_top_translation_m =
        Eigen::Vector3d{0.0, 0.0, 1.0e-4};

    const bool boundary_ok =
        initialized && adapter.apply_macro_boundary_sample(sample);
    const auto step = boundary_ok
        ? adapter.solve_current_pseudo_time_step(sample)
        : fall_n::fe2::ReducedRCManagedLocalStepResult{};

    bool saw_auto_plane = false;
    for (const auto& record : adapter.crack_plane_sequence_records()) {
        saw_auto_plane =
            saw_auto_plane ||
            (record.source ==
                 fall_n::ReducedRCManagedLocalCrackPlaneSource::
                     automatic &&
             record.activation_step == 12 &&
             std::abs(record.activation_time - 0.20) < 1.0e-14);
    }
    // The step converges before the automatic activation.
    CHECK((initialized && boundary_ok && step.converged));
    CHECK(adapter.active_crack_plane_count() == 2);
    // The automatic activation records its step and time.
    CHECK(saw_auto_plane);
}

TEST_CASE("automatic mode stays solvable after the first activation") {
    // With an empty crack-plane list the adapter seeds an inactive placeholder
    // plane. An inactive plane cuts no element and enriches no node, while the
    // per-node enriched DOF count is sized from the total plane count. Unless the
    // rebuild accounts for this, every enriched node owns a 3-DOF block that no
    // element assembles, leaving identically zero rows in the Jacobian.
    fall_n::fe2::ReducedRCManagedLocalPatchSpec auto_patch = make_patch();
    auto_patch.nz = 3;
    auto_patch.characteristic_length_m = 0.30;
    auto_patch.xfem_multiplane_mode =
        fall_n::fe2::ReducedRCManagedLocalMultiplaneMode::automatic;
    auto_patch.xfem_auto_plane_max_count = 1;
    auto_patch.xfem_auto_plane_onset_multiplier = 0.0;
    auto_patch.xfem_auto_plane_min_angle_deg = 5.0;
    auto_patch.xfem_auto_plane_min_spacing_factor = 0.0;

    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter;
    const bool initialized =
        adapter.initialize_managed_local_model(auto_patch);

    const auto step_at = [&](int index, double time, double uz) {
        fall_n::fe2::ReducedRCManagedLocalBoundarySample sample{};
        sample.site_index = auto_patch.site_index;
        sample.sample_index = index;
        sample.pseudo_time = time;
        sample.physical_time = time;
        sample.z_over_l = auto_patch.crack_z_over_l;
        sample.imposed_top_translation_m = Eigen::Vector3d{0.0, 0.0, uz};
        if (!adapter.apply_macro_boundary_sample(sample)) {
            return fall_n::fe2::ReducedRCManagedLocalStepResult{};
        }
        return adapter.solve_current_pseudo_time_step(sample);
    };

    const auto first = initialized
        ? step_at(12, 0.20, 1.0e-4)
        : fall_n::fe2::ReducedRCManagedLocalStepResult{};
    // The first step converges and activates a plane.
    CHECK((initialized && first.converged));
    CHECK(adapter.active_crack_plane_count() >= 1);

    // Solve once more on the model rebuilt around the activated automatic plane.
    const auto second = step_at(13, 0.21, 1.05e-4);
    CHECK(second.converged);
}

TEST_CASE("dual-resultant replay keeps the section moment observable") {
    const auto patch = make_patch();
    const auto history = make_history(patch);

    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapterOptions options{};
    options.downscaling_mode =
        fall_n::fe2::ReducedRCManagedXfemLocalModelAdapterOptions::
            DownscalingMode::macro_resultant_compliance;
    options.local_transition_steps = 2;
    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapter adapter{options};

    const auto replay = fall_n::run_reduced_rc_managed_local_model_replay(
        history,
        patch,
        adapter);

    CHECK(replay.completed());
    CHECK(replay.homogenized_response.is_valid());
    REQUIRE(replay.homogenized_response.resultants.size() > 1);
    // The section moment is finite and non-zero under the macro moment.
    CHECK(std::isfinite(replay.homogenized_response.resultants(1)));
    CHECK(std::abs(replay.homogenized_response.resultants(1)) > 0.0);
}
