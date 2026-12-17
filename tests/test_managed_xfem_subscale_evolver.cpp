// Tests the managed XFEM subscale evolver: output directories, adaptive transition control,
// boundary translation, section response, finite-difference tangent and checkpoints.

#include "src/validation/ManagedXfemSubscaleEvolver.hh"

#include <petsc.h>

#include "doctest.h"

#include <cmath>
#include <filesystem>

namespace {

fall_n::fe2::ReducedRCManagedLocalPatchSpec make_patch()
{
    fall_n::fe2::ReducedRCManagedLocalPatchSpec patch{};
    patch.site_index = 4;
    patch.characteristic_length_m = 0.12;
    patch.section_width_m = 0.20;
    patch.section_depth_m = 0.20;
    patch.nx = 1;
    patch.ny = 1;
    patch.nz = 2;
    patch.crack_z_over_l = 0.25;
    patch.longitudinal_bias_power = 1.4;
    patch.longitudinal_bias_location =
        fall_n::ReducedRCLocalLongitudinalBiasLocation::fixed_end;
    patch.boundary_mode =
        fall_n::ReducedRCManagedLocalBoundaryMode::affine_section_dirichlet;
    return patch;
}

fall_n::fe2::ReducedRCManagedXfemLocalModelAdapterOptions make_options()
{
    fall_n::fe2::ReducedRCManagedXfemLocalModelAdapterOptions options{};
    options.downscaling_mode =
        fall_n::fe2::ReducedRCManagedXfemLocalModelAdapterOptions::
            DownscalingMode::section_kinematics_only;
    options.local_transition_steps = 1;
    return options;
}

} // namespace

static_assert(fall_n::fe2::LocalModelAdapter<
              fall_n::fe2::ManagedXfemSubscaleEvolver>);

TEST_CASE("VTK output directories are named by site and parent element")
{
    const auto patch = make_patch();
    const auto options = make_options();

    // Written under the system temporary directory and removed afterwards.
    const auto vtk_root =
        std::filesystem::temp_directory_path() /
        "fall_n_managed_xfem_site_id_test";
    std::filesystem::remove_all(vtk_root);

    fall_n::fe2::ManagedXfemSubscaleEvolver indexed{42, patch, options};
    indexed.configure_vtk_output(vtk_root);
    CHECK(std::filesystem::exists(
        vtk_root / "site_00004_element_00042"));

    // Site index 0 is a valid site, not a missing one.
    auto zero_site_patch = patch;
    zero_site_patch.site_index = 0;
    zero_site_patch.crack_position_inferred_from_macro = true;
    fall_n::fe2::ManagedXfemSubscaleEvolver zero_site{
        42, zero_site_patch, options};
    zero_site.configure_vtk_output(vtk_root);
    CHECK(std::filesystem::exists(
        vtk_root / "site_00000_element_00042"));

    std::filesystem::remove_all(vtk_root);
}

TEST_CASE("adaptive transition control picks steps and bisections from the demand")
{
    fall_n::fe2::ManagedXfemAdaptiveTransitionPolicy policy{};
    policy.enabled = true;
    policy.min_transition_steps = 1;
    policy.base_transition_steps = 2;
    policy.max_transition_steps = 8;
    policy.min_bisections = 3;
    policy.base_bisections = 5;
    policy.max_bisections = 10;
    policy.high_iteration_threshold = 6;

    // A small control increment takes the fast path.
    Eigen::Vector<double, 6> delta = Eigen::Vector<double, 6>::Zero();
    const auto fast =
        fall_n::fe2::select_managed_xfem_transition_control(
            policy, 2, 5, delta, 2, false);
    CHECK(fast.adaptive);
    CHECK(fast.transition_steps == 1);
    CHECK(fast.max_bisections == 3);
    CHECK(fast.reason == "low_increment_fast_path");

    // A large curvature increment takes the maximum.
    delta[1] = 2.0 * policy.curvature_scale;
    const auto critical =
        fall_n::fe2::select_managed_xfem_transition_control(
            policy, 2, 5, delta, 2, false);
    CHECK(critical.transition_steps == 8);
    CHECK(critical.max_bisections == 10);
    CHECK(critical.reason == "critical_control_increment");

    // Many iterations in the previous solve also take the maximum.
    delta.setZero();
    const auto pressure =
        fall_n::fe2::select_managed_xfem_transition_control(
            policy, 2, 5, delta, 7, false);
    CHECK(pressure.transition_steps == 8);
    CHECK(pressure.max_bisections == 10);
    CHECK(pressure.reason == "previous_solver_pressure");
}

TEST_CASE("macro relative top translation replaces the imposed translation")
{
    fall_n::fe2::ReducedRCManagedLocalBoundarySample boundary{};
    boundary.imposed_top_translation_m =
        Eigen::Vector3d{0.0, 0.0, 99.0};
    fall_n::fe2::detail::impose_macro_relative_top_translation(
        boundary, Eigen::Vector3d{1.2e-6, -4.0e-7, 7.0e-7});
    CHECK(std::abs(boundary.tip_drift_m - 1.2e-6) < 1.0e-14);
    CHECK(std::abs(boundary.imposed_top_translation_m.x() - 1.2e-6) <
          1.0e-14);
    CHECK(std::abs(boundary.imposed_top_translation_m.y() + 4.0e-7) <
          1.0e-14);
    CHECK(std::abs(boundary.imposed_top_translation_m.z() - 7.0e-7) <
          1.0e-14);
}

TEST_CASE("evolver solves, reports a section response and restores checkpoints")
{
    const auto patch = make_patch();
    const auto options = make_options();

    fall_n::fe2::ManagedXfemSubscaleEvolver evolver{4, patch, options};

    fall_n::fe2::SectionKinematics kin_a{};
    fall_n::fe2::SectionKinematics kin_b{};
    kin_a.E = kin_b.E = options.concrete_elastic_modulus_mpa;
    kin_a.nu = kin_b.nu = options.concrete_poisson_ratio;
    kin_a.G = kin_b.G =
        options.concrete_elastic_modulus_mpa /
        (2.0 * (1.0 + options.concrete_poisson_ratio));
    kin_a.kappa_y = 0.0010;
    kin_b.kappa_y = 0.0040;
    kin_a.kappa_z = -0.0005;
    kin_b.kappa_z = 0.0015;

    evolver.update_kinematics(kin_a, kin_b);
    const auto first = evolver.solve_step(0.0);
    REQUIRE(first.converged);
    CHECK(evolver.parent_element_id() == 4);

    const auto response = evolver.section_response(
        patch.section_width_m, patch.section_depth_m);
    CHECK(response.status == fall_n::fe2::ResponseStatus::Ok);
    CHECK(response.tangent(0, 0) > 0.0);
    CHECK(std::isfinite(response.tangent(1, 1)));
    CHECK(std::abs(response.tangent(1, 1)) > 0.0);
    CHECK(std::isfinite(response.tangent(2, 2)));
    CHECK(std::abs(response.tangent(2, 2)) > 0.0);

    // A forced finite-difference tangent fills the axial and bending columns only.
    fall_n::fe2::HomogenizedTangentFiniteDifferenceSettings fd_settings{};
    fd_settings.scheme =
        fall_n::fe2::HomogenizedFiniteDifferenceScheme::Forward;
    fd_settings.relative_perturbation = 5.0e-5;
    fd_settings.absolute_perturbation_floor = 1.0e-7;
    evolver.set_finite_difference_tangent_settings(fd_settings);
    evolver.set_tangent_computation_mode(
        fall_n::fe2::TangentComputationMode::ForceAdaptiveFiniteDifference);
    const auto fd_response = evolver.section_response(
        patch.section_width_m, patch.section_depth_m, 1.0e-7);
    CHECK(fd_response.tangent_scheme ==
          fall_n::fe2::TangentLinearizationScheme::AdaptiveFiniteDifference);
    CHECK(fd_response.condensed_tangent_status ==
          fall_n::fe2::CondensedTangentStatus::ForcedAdaptiveFiniteDifference);
    CHECK(fd_response.tangent_column_valid[0]);
    CHECK(fd_response.tangent_column_valid[1]);
    CHECK(fd_response.tangent_column_valid[2]);
    CHECK(!fd_response.tangent_column_valid[3]);
    CHECK(fd_response.perturbation_sizes[0] > 0.0);
    evolver.set_tangent_computation_mode(
        fall_n::fe2::TangentComputationMode::PreferLinearizedCondensation);

    // Restoring a checkpoint rewinds the step count and keeps the initialization count.
    const auto checkpoint = evolver.capture_checkpoint();
    REQUIRE(checkpoint.adapter_checkpoint.has_value());
    CHECK(checkpoint.adapter_checkpoint->model_checkpoint.has_value());
    const auto checkpoint_initializations =
        checkpoint.adapter_checkpoint->initialization_count;
    evolver.end_of_step(0.0);
    CHECK(evolver.step_count() == 1);

    evolver.restore_checkpoint(checkpoint);
    CHECK(evolver.step_count() == 0);
    const auto restored_checkpoint = evolver.capture_checkpoint();
    REQUIRE(restored_checkpoint.adapter_checkpoint.has_value());
    CHECK(restored_checkpoint.adapter_checkpoint->model_checkpoint.has_value());
    CHECK(restored_checkpoint.adapter_checkpoint->initialization_count ==
          checkpoint_initializations);
    const auto second = evolver.solve_step(0.1);
    REQUIRE(second.converged);
    evolver.commit_state();
    CHECK(!evolver.committed_material_history_packet().samples.empty());
    CHECK(evolver.committed_material_history_packet()
              .last_committed_sample() != nullptr);

    const auto taxonomy =
        fall_n::fe2::ManagedXfemSubscaleEvolver::local_model_taxonomy();
    CHECK(taxonomy.discretization_kind ==
          fall_n::LocalModelDiscretizationKind::xfem_enriched_continuum);
    CHECK(taxonomy.suitable_for_future_multiscale_local_model);
}
