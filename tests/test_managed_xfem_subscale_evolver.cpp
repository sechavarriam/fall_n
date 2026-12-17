// Tests the managed XFEM subscale evolver: output directories, adaptive transition control,
// boundary translation, section response, finite-difference tangent and checkpoints.

#include "src/validation/ManagedXfemSubscaleEvolver.hh"

#include <petsc.h>

#include "doctest.h"

#include <cmath>
#include <filesystem>

namespace {

fall_n::fe2::PatchSpec make_patch()
{
    fall_n::fe2::PatchSpec patch{};
    patch.site = 4;
    patch.length_m = 0.12;
    patch.width_m = 0.20;
    patch.depth_m = 0.20;
    patch.nx = 1;
    patch.ny = 1;
    patch.nz = 2;
    patch.crack_z_over_l = 0.25;
    patch.bias_power = 1.4;
    patch.bias_end =
        fall_n::ReducedRCLocalLongitudinalBiasLocation::fixed_end;
    patch.boundary_mode =
        fall_n::ReducedRCManagedLocalBoundaryMode::affine_section_dirichlet;
    return patch;
}

fall_n::fe2::XfemPatchOptions make_options()
{
    fall_n::fe2::XfemPatchOptions options{};
    options.downscaling =
        fall_n::fe2::XfemPatchOptions::
            PatchDownscaling::kinematic;
    options.transition_steps = 1;
    return options;
}

} // namespace

static_assert(fall_n::fe2::LocalModel<
              fall_n::fe2::XfemLocal>);

TEST_CASE("VTK output directories are named by site and parent element")
{
    const auto patch = make_patch();
    const auto options = make_options();

    // Written under the system temporary directory and removed afterwards.
    const auto vtk_root =
        std::filesystem::temp_directory_path() /
        "fall_n_managed_xfem_site_id_test";
    std::filesystem::remove_all(vtk_root);

    fall_n::fe2::XfemLocal indexed{42, patch, options};
    indexed.set_vtk_root(vtk_root);
    CHECK(std::filesystem::exists(
        vtk_root / "site_00004_element_00042"));

    // Site index 0 is a valid site, not a missing one.
    auto zero_site_patch = patch;
    zero_site_patch.site = 0;
    zero_site_patch.inferred_crack = true;
    fall_n::fe2::XfemLocal zero_site{
        42, zero_site_patch, options};
    zero_site.set_vtk_root(vtk_root);
    CHECK(std::filesystem::exists(
        vtk_root / "site_00000_element_00042"));

    std::filesystem::remove_all(vtk_root);
}

TEST_CASE("adaptive transition control picks steps and bisections from the demand")
{
    fall_n::fe2::TransitionOptions policy{};
    policy.enabled = true;
    policy.min_steps = 1;
    policy.base_steps = 2;
    policy.max_steps = 8;
    policy.min_cuts = 3;
    policy.base_cuts = 5;
    policy.max_cuts = 10;
    policy.hard_iter = 6;

    // A small control increment takes the fast path.
    Eigen::Vector<double, 6> delta = Eigen::Vector<double, 6>::Zero();
    const auto fast =
        fall_n::fe2::transition_control(
            policy, 2, 5, delta, 2, false);
    CHECK(fast.adaptive);
    CHECK(fast.num_steps == 1);
    CHECK(fast.max_cuts == 3);
    CHECK(fast.reason == "low_increment_fast_path");

    // A large curvature increment takes the maximum.
    delta[1] = 2.0 * policy.curvature_scale;
    const auto critical =
        fall_n::fe2::transition_control(
            policy, 2, 5, delta, 2, false);
    CHECK(critical.num_steps == 8);
    CHECK(critical.max_cuts == 10);
    CHECK(critical.reason == "critical_control_increment");

    // Many iterations in the previous solve also take the maximum.
    delta.setZero();
    const auto pressure =
        fall_n::fe2::transition_control(
            policy, 2, 5, delta, 7, false);
    CHECK(pressure.num_steps == 8);
    CHECK(pressure.max_cuts == 10);
    CHECK(pressure.reason == "previous_solver_pressure");
}

TEST_CASE("macro relative top translation replaces the imposed translation")
{
    fall_n::fe2::SiteSample boundary{};
    boundary.top_translation =
        Eigen::Vector3d{0.0, 0.0, 99.0};
    fall_n::fe2::detail::set_top_translation(
        boundary, Eigen::Vector3d{1.2e-6, -4.0e-7, 7.0e-7});
    CHECK(std::abs(boundary.tip_drift - 1.2e-6) < 1.0e-14);
    CHECK(std::abs(boundary.top_translation.x() - 1.2e-6) <
          1.0e-14);
    CHECK(std::abs(boundary.top_translation.y() + 4.0e-7) <
          1.0e-14);
    CHECK(std::abs(boundary.top_translation.z() - 7.0e-7) <
          1.0e-14);
}

TEST_CASE("evolver solves, reports a section response and restores checkpoints")
{
    const auto patch = make_patch();
    const auto options = make_options();

    fall_n::fe2::XfemLocal evolver{4, patch, options};

    fall_n::fe2::SectionKinematics kin_a{};
    fall_n::fe2::SectionKinematics kin_b{};
    kin_a.E = kin_b.E = options.concrete_elastic_modulus_mpa;
    kin_a.nu = kin_b.nu = options.nu;
    kin_a.G = kin_b.G =
        options.concrete_elastic_modulus_mpa /
        (2.0 * (1.0 + options.nu));
    kin_a.kappa_y = 0.0010;
    kin_b.kappa_y = 0.0040;
    kin_a.kappa_z = -0.0005;
    kin_b.kappa_z = 0.0015;

    evolver.drive(kin_a, kin_b);
    const auto first = evolver.solve_step(0.0);
    REQUIRE(first.converged);
    CHECK(evolver.element_id() == 4);

    const auto response = evolver.response(
        patch.width_m, patch.depth_m);
    CHECK(response.status == fall_n::fe2::ResponseStatus::ok);
    CHECK(response.tangent(0, 0) > 0.0);
    CHECK(std::isfinite(response.tangent(1, 1)));
    CHECK(std::abs(response.tangent(1, 1)) > 0.0);
    CHECK(std::isfinite(response.tangent(2, 2)));
    CHECK(std::abs(response.tangent(2, 2)) > 0.0);

    // A forced finite-difference tangent fills the axial and bending columns only.
    fall_n::fe2::FdTangentOptions fd_settings{};
    fd_settings.scheme =
        fall_n::fe2::FdScheme::forward;
    fd_settings.h_rel = 5.0e-5;
    fd_settings.min_h = 1.0e-7;
    evolver.set_fd_tangent(fd_settings);
    evolver.set_tangent_mode(
        fall_n::fe2::TangentMode::fd_only);
    const auto fd_response = evolver.response(
        patch.width_m, patch.depth_m, 1.0e-7);
    CHECK(fd_response.scheme ==
          fall_n::fe2::TangentScheme::adaptive_fd);
    CHECK(fd_response.condensed_tangent_status ==
          fall_n::fe2::CondensationStatus::forced_fd);
    CHECK(fd_response.tangent_column_valid[0]);
    CHECK(fd_response.tangent_column_valid[1]);
    CHECK(fd_response.tangent_column_valid[2]);
    CHECK(!fd_response.tangent_column_valid[3]);
    CHECK(fd_response.perturbation_sizes[0] > 0.0);
    evolver.set_tangent_mode(
        fall_n::fe2::TangentMode::condensed);

    // Restoring a checkpoint rewinds the step count and keeps the initialization count.
    const auto checkpoint = evolver.checkpoint();
    REQUIRE(checkpoint.adapter.has_value());
    CHECK(checkpoint.adapter->model.has_value());
    const auto checkpoint_initializations =
        checkpoint.adapter->num_initializations;
    evolver.finish_step(0.0);
    CHECK(evolver.num_steps() == 1);

    evolver.restore(checkpoint);
    CHECK(evolver.num_steps() == 0);
    const auto restored_checkpoint = evolver.checkpoint();
    REQUIRE(restored_checkpoint.adapter.has_value());
    CHECK(restored_checkpoint.adapter->model.has_value());
    CHECK(restored_checkpoint.adapter->num_initializations ==
          checkpoint_initializations);
    const auto second = evolver.solve_step(0.1);
    REQUIRE(second.converged);
    evolver.commit();
    CHECK(!evolver.committed_history().samples.empty());
    CHECK(evolver.committed_history()
              .last_committed() != nullptr);

    const auto taxonomy =
        fall_n::fe2::XfemLocal::local_model_taxonomy();
    CHECK(taxonomy.discretization_kind ==
          fall_n::LocalModelDiscretizationKind::xfem_enriched_continuum);
    CHECK(taxonomy.suitable_for_future_multiscale_local_model);
}
