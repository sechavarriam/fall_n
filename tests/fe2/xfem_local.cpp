// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests fe2::XfemLocal, the XFEM local model: output directories, adaptive transition control,
// boundary translation, section response, finite-difference tangent and checkpoints.

#include <fall_n/fe2/XfemLocal.hh>
#include <fall_n/geom/SectionShape.hh>

#include <petsc.h>

#include "doctest.h"
#include "paths.hh"

#include <cmath>
#include <filesystem>
#include <tuple>
#include <utility>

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
    patch.bias_end = fall_n::mesh::BiasEnd::z_min;
    return patch;
}

fall_n::fe2::XfemPatchOptions make_options()
{
    fall_n::fe2::XfemPatchOptions options{};
    options.downscaling = fall_n::fe2::XfemPatchOptions::PatchDownscaling::kinematic;
    options.transition_steps = 1;
    return options;
}

// A patch that stays linear elastic: in automatic mode the seed plane is inactive, and with no
// finish_step call no plane is activated, so no element is cut.
fall_n::fe2::PatchSpec make_elastic_patch()
{
    auto patch = make_patch();
    patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::automatic;
    return patch;
}

// End-face kinematics with the given section strains and the given translation of the axis.
fall_n::fe2::SectionKinematics make_face(double eps_0,
                                         double kappa_y,
                                         double kappa_z,
                                         const Eigen::Vector3d& u_local = Eigen::Vector3d::Zero())
{
    fall_n::fe2::SectionKinematics face{};
    face.eps_0 = eps_0;
    face.kappa_y = kappa_y;
    face.kappa_z = kappa_z;
    face.u_local = u_local;
    return face;
}

} // namespace

static_assert(fall_n::fe2::LocalModel<fall_n::fe2::XfemLocal>);

TEST_CASE("VTK output directories are named by site and parent element")
{
    const auto patch = make_patch();
    const auto options = make_options();

    const auto vtk_root = fall_n::test::out_dir("fe2.xfem_local");

    fall_n::fe2::XfemLocal indexed{42, patch, options};
    indexed.set_output_root(vtk_root);
    CHECK(std::filesystem::exists(vtk_root / "site_00004_element_00042"));

    // Site index 0 is a valid site, not a missing one.
    auto zero_site_patch = patch;
    zero_site_patch.site = 0;
    zero_site_patch.inferred_crack = true;
    fall_n::fe2::XfemLocal zero_site{42, zero_site_patch, options};
    zero_site.set_output_root(vtk_root);
    CHECK(std::filesystem::exists(vtk_root / "site_00000_element_00042"));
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
    const auto fast = fall_n::fe2::transition_control(policy, 2, 5, delta, 2, false);
    CHECK(fast.adaptive);
    CHECK(fast.num_steps == 1);
    CHECK(fast.max_cuts == 3);
    CHECK(fast.reason == "low_increment_fast_path");

    // A large curvature increment takes the maximum.
    delta[1] = 2.0 * policy.curvature_scale;
    const auto critical = fall_n::fe2::transition_control(policy, 2, 5, delta, 2, false);
    CHECK(critical.num_steps == 8);
    CHECK(critical.max_cuts == 10);
    CHECK(critical.reason == "critical_control_increment");

    // Many iterations in the previous solve also take the maximum.
    delta.setZero();
    const auto pressure = fall_n::fe2::transition_control(policy, 2, 5, delta, 7, false);
    CHECK(pressure.num_steps == 8);
    CHECK(pressure.max_cuts == 10);
    CHECK(pressure.reason == "previous_solver_pressure");
}

TEST_CASE("macro relative translation replaces the lateral imposed translation")
{
    fall_n::fe2::SiteSample boundary{};
    boundary.top_translation = Eigen::Vector3d{0.0, 0.0, 99.0};
    fall_n::fe2::detail::set_lateral_translation(boundary,
                                                 Eigen::Vector3d{1.2e-6, -4.0e-7, 7.0e-7});
    CHECK(std::abs(boundary.tip_drift - 1.2e-6) < 1.0e-14);
    CHECK(std::abs(boundary.top_translation.x() - 1.2e-6) < 1.0e-14);
    CHECK(std::abs(boundary.top_translation.y() + 4.0e-7) < 1.0e-14);
    // the axial translation stays ε₀ L
    CHECK(boundary.top_translation.z() == 99.0);
}

TEST_CASE("the local model solves, reports a section response and restores checkpoints")
{
    const auto patch = make_patch();
    const auto options = make_options();

    fall_n::fe2::XfemLocal local_model{4, patch, options};

    fall_n::fe2::SectionKinematics kin_a{};
    fall_n::fe2::SectionKinematics kin_b{};
    kin_a.E = kin_b.E = options.elastic_modulus;
    kin_a.nu = kin_b.nu = options.nu;
    kin_a.G = kin_b.G = options.elastic_modulus / (2.0 * (1.0 + options.nu));
    kin_a.kappa_y = 0.0010;
    kin_b.kappa_y = 0.0040;
    kin_a.kappa_z = -0.0005;
    kin_b.kappa_z = 0.0015;

    local_model.drive(kin_a, kin_b);
    const auto first = local_model.solve_step(0.0);
    REQUIRE(first.converged);
    CHECK(local_model.element_id() == 4);

    const auto response = local_model.response(patch.width_m, patch.depth_m);
    CHECK(response.status == fall_n::fe2::ResponseStatus::ok);
    CHECK(response.tangent(0, 0) > 0.0);
    CHECK(std::isfinite(response.tangent(1, 1)));
    CHECK(std::abs(response.tangent(1, 1)) > 0.0);
    CHECK(std::isfinite(response.tangent(2, 2)));
    CHECK(std::abs(response.tangent(2, 2)) > 0.0);

    // A forced finite-difference tangent fills the axial and bending columns only.
    fall_n::fe2::FdTangentOptions fd_options{};
    fd_options.scheme = fall_n::fe2::FdScheme::forward;
    fd_options.h_rel = 5.0e-5;
    fd_options.min_h = 1.0e-7;
    local_model.set_fd_tangent(fd_options);
    local_model.set_tangent_mode(fall_n::fe2::TangentMode::fd_only);
    const auto fd_response = local_model.response(patch.width_m, patch.depth_m, 1.0e-7);
    CHECK(fd_response.scheme == fall_n::fe2::TangentScheme::adaptive_fd);
    CHECK(fd_response.condensation.status == fall_n::fe2::CondensationStatus::forced_fd);
    CHECK(fd_response.tangent_column_valid[0]);
    CHECK(fd_response.tangent_column_valid[1]);
    CHECK(fd_response.tangent_column_valid[2]);
    CHECK(!fd_response.tangent_column_valid[3]);
    CHECK(fd_response.perturbation_sizes[0] > 0.0);
    local_model.set_tangent_mode(fall_n::fe2::TangentMode::condensed);

    // Restoring a checkpoint rewinds the step count and keeps the initialization count.
    const auto checkpoint = local_model.checkpoint();
    REQUIRE(checkpoint.adapter.has_value());
    CHECK(checkpoint.adapter->model.has_value());
    const auto initializations = checkpoint.adapter->num_initializations;
    local_model.finish_step(0.0);
    CHECK(local_model.num_steps() == 1);

    local_model.restore(checkpoint);
    CHECK(local_model.num_steps() == 0);
    const auto restored = local_model.checkpoint();
    REQUIRE(restored.adapter.has_value());
    CHECK(restored.adapter->model.has_value());
    CHECK(restored.adapter->num_initializations == initializations);
    const auto second = local_model.solve_step(0.1);
    REQUIRE(second.converged);
    local_model.commit();
    CHECK(!local_model.committed_history().samples.empty());
    CHECK(local_model.committed_history().last_committed() != nullptr);
}

TEST_CASE("revert returns to the committed sample, response, drive and patch state")
{
    const auto patch = make_elastic_patch();
    fall_n::fe2::XfemLocal local_model{4, patch, make_options()};

    // first step, committed by the automatic rule
    local_model.drive(make_face(0.0, 2.0e-5, 0.0), make_face(0.0, 2.0e-5, 0.0));
    REQUIRE(local_model.solve_step(0.0).converged);
    const auto committed = local_model.last_response();
    REQUIRE(std::abs(committed.forces[1]) > 0.0);

    // second step with another curvature, left as a trial state
    local_model.set_commit_rule(fall_n::solve::CommitRule::manual);
    local_model.drive(make_face(0.0, 5.0e-5, 0.0), make_face(0.0, 5.0e-5, 0.0));
    REQUIRE(local_model.solve_step(0.1).converged);
    REQUIRE(std::abs(local_model.last_response().forces[1] - committed.forces[1]) >
            0.5 * std::abs(committed.forces[1]));

    local_model.revert();
    CHECK(local_model.last_response().forces == committed.forces);
    CHECK(local_model.last_sample().curvature_y == doctest::Approx(2.0e-5));
    CHECK(local_model.trial_history().samples.size() ==
          local_model.committed_history().samples.size());
    const auto checkpoint = local_model.checkpoint();
    REQUIRE(checkpoint.adapter.has_value());
    CHECK(checkpoint.adapter->accepted_boundary.curvature_y == doctest::Approx(2.0e-5));

    // the next solve, without a new drive, solves the committed state again
    REQUIRE(local_model.solve_step(0.2).converged);
    CHECK(local_model.last_sample().curvature_y == doctest::Approx(2.0e-5));
    CHECK(local_model.last_response().forces[1] ==
          doctest::Approx(committed.forces[1]).epsilon(1.0e-8));
}

TEST_CASE("the finite-difference check compares the patch tangent with the differences")
{
    const auto patch = make_elastic_patch();
    fall_n::fe2::XfemLocal local_model{4, patch, make_options()};
    local_model.drive(make_face(0.0, 2.0e-5, 0.0), make_face(0.0, 2.0e-5, 0.0));
    REQUIRE(local_model.solve_step(0.0).converged);

    // The diagonal secant of the patch and the differences of its forces never agree to 1e-12,
    // so a check with that tolerance must reject the secant.
    fall_n::fe2::FdTangentOptions strict{};
    strict.scheme = fall_n::fe2::FdScheme::forward;
    strict.check_rtol = 1.0e-12;
    strict.column_rtol = 1.0e-12;
    local_model.set_fd_tangent(strict);
    local_model.set_tangent_mode(fall_n::fe2::TangentMode::fd_only);
    const auto response = local_model.response(patch.width_m, patch.depth_m);
    CHECK(response.check.relative_gap > 0.0);
    CHECK(response.check.max_column_gap > 0.0);
    CHECK(response.check.status == fall_n::fe2::CheckStatus::rejected);
}

TEST_CASE("the axial strain of the control moves the loaded face")
{
    // Without Poisson's ratio the clamped faces do not restrain the axial strain, so the patch
    // carries N = E A ε₀ exactly.
    const auto patch = make_elastic_patch();
    auto options = make_options();
    options.nu = 0.0;
    const double axial_stiffness = options.elastic_modulus * patch.width_m * patch.depth_m;

    fall_n::fe2::XfemLocal local_model{4, patch, options};
    local_model.drive(make_face(1.0e-5, 0.0, 0.0), make_face(1.0e-5, 0.0, 0.0));
    REQUIRE(local_model.solve_step(0.0).converged);
    const auto condensed = local_model.response(patch.width_m, patch.depth_m);
    CHECK(condensed.forces[0] == doctest::Approx(axial_stiffness * 1.0e-5).epsilon(1.0e-6));

    // The completion would put E·(2b)·h on a null axial column; only the differences of the
    // patch give E·b·h.
    fall_n::fe2::FdTangentOptions fd_options{};
    fd_options.scheme = fall_n::fe2::FdScheme::forward;
    local_model.set_fd_tangent(fd_options);
    local_model.set_tangent_mode(fall_n::fe2::TangentMode::fd_only);
    const auto fd_response = local_model.response(2.0 * patch.width_m, patch.depth_m);
    CHECK(fd_response.tangent_column_valid[0]);
    CHECK(fd_response.tangent(0, 0) == doctest::Approx(axial_stiffness).epsilon(1.0e-6));
    CHECK(std::abs(fd_response.tangent(1, 0)) < 1.0e-6 * axial_stiffness * patch.width_m);
}

TEST_CASE("a reversed macro shear reverses the imposed lateral translation")
{
    const auto patch = make_elastic_patch();
    auto options = make_options();
    options.downscaling = fall_n::fe2::XfemPatchOptions::PatchDownscaling::shear_dual;

    // shear V_z only: no strain, so the lateral translation of the loaded face is the only load
    const auto solve_with_shear = [&](double shear_z) {
        fall_n::fe2::XfemLocal local_model{4, patch, options};
        fall_n::fe2::SectionState state{};
        state.forces[4] = shear_z;
        local_model.set_macro_state(state);
        const bool converged = local_model.solve_step(0.0).converged;
        return std::tuple{converged, local_model.last_sample().base_shear,
                          local_model.last_response().forces[1]};
    };
    const auto [converged_plus, shear_plus, moment_plus] = solve_with_shear(0.01);
    const auto [converged_minus, shear_minus, moment_minus] = solve_with_shear(-0.01);
    REQUIRE(converged_plus);
    REQUIRE(converged_minus);
    CHECK(shear_plus == doctest::Approx(-shear_minus));
    CHECK(std::abs(moment_plus) > 0.0);
    CHECK(moment_minus == doctest::Approx(-moment_plus).epsilon(1.0e-8));
}

TEST_CASE("the boundary of the patch does not depend on the VTK placement")
{
    auto options = make_options();
    options.downscaling = fall_n::fe2::XfemPatchOptions::PatchDownscaling::tip_drift;

    // A beam along global x, so the local axes are the global ones; face B moves along the axis
    // and across it.
    const auto face_a = make_face(0.0, 0.0, 0.0);
    const auto face_b = make_face(0.0, 0.0, 0.0, Eigen::Vector3d{1.0e-6, 2.0e-6, -3.0e-6});
    const auto solve_with = [&](bool global_placement) {
        auto patch = make_elastic_patch();
        patch.output.global = global_placement;
        patch.output.e_x = {0.0, 0.0, -1.0};
        patch.output.e_y = {0.0, 1.0, 0.0};
        patch.output.e_z = {1.0, 0.0, 0.0};
        fall_n::fe2::XfemLocal local_model{4, patch, options};
        local_model.drive(face_a, face_b);
        const bool converged = local_model.solve_step(0.0).converged;
        return std::pair{converged, local_model.last_response().forces};
    };
    const auto [placed_converged, placed] = solve_with(true);
    const auto [unplaced_converged, unplaced] = solve_with(false);
    REQUIRE(placed_converged);
    REQUIRE(unplaced_converged);
    CHECK(placed.norm() > 0.0);
    CHECK((placed - unplaced).norm() <= 1.0e-12 * placed.norm());
}

TEST_CASE("revert after a plane activation keeps the rebuilt patch")
{
    auto patch = make_elastic_patch();
    patch.automatic_planes.max_count = 1;
    patch.automatic_planes.onset_multiplier = 0.0;
    patch.automatic_planes.min_angle_deg = 5.0;
    patch.automatic_planes.min_spacing_factor = 0.0;
    fall_n::fe2::XfemLocal local_model{4, patch, make_options()};
    local_model.drive(make_face(0.0, 2.0e-5, 0.0), make_face(0.0, 2.0e-5, 0.0));
    REQUIRE(local_model.solve_step(0.0).converged);

    // the accepted step activates a plane and rebuilds the patch
    local_model.finish_step(0.0);
    REQUIRE(local_model.num_active_planes() == 1);

    // the committed patch is the rebuilt one, so revert puts it back
    local_model.revert();
    CHECK(local_model.num_active_planes() == 1);
    CHECK(local_model.solve_step(0.1).converged);
}

TEST_CASE("the material-history key names the station of the sample")
{
    const auto patch = make_elastic_patch();
    fall_n::fe2::XfemLocal local_model{4, patch, make_options()};
    local_model.drive(make_face(0.0, 2.0e-5, 0.0), make_face(0.0, 2.0e-5, 0.0));
    REQUIRE(local_model.solve_step(0.0).converged);

    REQUIRE(!local_model.trial_history().samples.empty());
    const auto& key = local_model.trial_history().samples.back().key;
    CHECK(key.site.element_id == 4);
    CHECK(key.site_index == 0);
    // ξ of the station z/L = crack_z_over_l, and the section centroid
    CHECK(key.xi == doctest::Approx(2.0 * patch.crack_z_over_l - 1.0));
    CHECK(key.y == 0.0);
    CHECK(key.z == 0.0);
}

TEST_CASE("an uncracked patch reports no crack")
{
    const auto patch = make_elastic_patch();
    fall_n::fe2::XfemLocal local_model{4, patch, make_options()};
    local_model.drive(make_face(0.0, 2.0e-5, 0.0), make_face(0.0, 2.0e-5, 0.0));
    REQUIRE(local_model.solve_step(0.0).converged);
    REQUIRE(local_model.num_active_planes() == 0);

    const auto report = local_model.crack_report();
    CHECK(report.num_cracks == 0);
    CHECK(report.num_cracked_points == 0);
    CHECK(!report.has_damage);
}

TEST_CASE("the torsion entry of the completed tangent is G J of the rectangle")
{
    const auto patch = make_elastic_patch();
    const auto options = make_options();
    fall_n::fe2::XfemLocal local_model{4, patch, options};
    local_model.drive(make_face(0.0, 2.0e-5, 0.0), make_face(0.0, 2.0e-5, 0.0));
    REQUIRE(local_model.solve_step(0.0).converged);

    const double b = 0.30;
    const double h = 0.50;
    const double shear_modulus = options.elastic_modulus / (2.0 * (1.0 + options.nu));
    const auto response = local_model.response(b, h);
    CHECK(response.tangent(5, 5) ==
          doctest::Approx(shear_modulus * fall_n::geom::Rectangle{b, h}.torsion_constant()));
}
