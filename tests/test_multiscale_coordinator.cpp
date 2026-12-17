// Tests MultiscaleCoordinator, which turns beam section kinematics into continuum
// sub-models: single and multiple elements, report statistics, clear and rebuild,
// zero and mixed displacement states, rotated elements, repeated parent elements and
// longitudinal mesh bias. Section kinematics are built by hand, without a beam solve.

#include <cmath>
#include <cstring>
#include <vector>
#include <array>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include "header_files.hh"

static constexpr double tol = 1e-10;


// ── Helper: make ElementKinematics for an axis-aligned beam ──────────────────

static fall_n::fe2::ElementKinematics make_beam_kinematics(
    std::size_t id,
    double x_A, double x_B,
    const Eigen::Vector3d& u_A, const Eigen::Vector3d& theta_A,
    const Eigen::Vector3d& u_B, const Eigen::Vector3d& theta_B)
{
    fall_n::fe2::ElementKinematics ek;
    ek.element_id = id;

    ek.endpoint_A = {x_A, 0.0, 0.0};
    ek.endpoint_B = {x_B, 0.0, 0.0};
    ek.up_direction = {0.0, 1.0, 0.0};

    // Beam along global X → R = I (local x = global X)
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();

    ek.kin_A.centroid = Eigen::Vector3d(x_A, 0.0, 0.0);
    ek.kin_A.R = R;
    ek.kin_A.u_local = u_A;
    ek.kin_A.theta_local = theta_A;
    ek.kin_A.E = 200.0;  ek.kin_A.G = 80.0;  ek.kin_A.nu = 0.25;

    ek.kin_B.centroid = Eigen::Vector3d(x_B, 0.0, 0.0);
    ek.kin_B.R = R;
    ek.kin_B.u_local = u_B;
    ek.kin_B.theta_local = theta_B;
    ek.kin_B.E = 200.0;  ek.kin_B.G = 80.0;  ek.kin_B.nu = 0.25;

    return ek;
}


// =============================================================================
//  Single-element downscaling
// =============================================================================

TEST_CASE("single-element downscaling") {
    fall_n::fe2::MultiscaleCoordinator coord;

    auto ek = make_beam_kinematics(
        42,
        0.0, 2.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.003, 0.0), Eigen::Vector3d(0.0, 0.0, 0.001));

    coord.add_critical_element(std::move(ek));
    CHECK(coord.num_critical() == 1);
    CHECK(!coord.is_built());

    fall_n::fe2::SubModelSpec spec{0.3, 0.5, 2, 2, 4};
    coord.build_sub_models(spec);

    CHECK(coord.is_built());
    REQUIRE(coord.sub_models().size() == 1);

    const auto& sub = coord.sub_models()[0];
    CHECK(sub.parent_element_id == 42);
    CHECK(sub.grid.num_nodes() == 3 * 3 * 5);
    CHECK(sub.grid.num_cells() == 2 * 2 * 4);
    CHECK(!sub.bc_min_z.empty());
    CHECK(!sub.bc_max_z.empty());
}


// =============================================================================
//  Multi-element downscaling
// =============================================================================

TEST_CASE("multi-element downscaling") {
    fall_n::fe2::MultiscaleCoordinator coord;

    // Element 0: beam from x=0 to x=3
    coord.add_critical_element(make_beam_kinematics(
        0, 0.0, 3.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.001, 0.0, 0.0), Eigen::Vector3d::Zero()));

    // Element 1: beam from x=3 to x=6
    coord.add_critical_element(make_beam_kinematics(
        1, 3.0, 6.0,
        Eigen::Vector3d(0.001, 0.0, 0.0), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.002, 0.001, 0.0), Eigen::Vector3d(0.0, 0.0, 0.0005)));

    CHECK(coord.num_critical() == 2);

    fall_n::fe2::SubModelSpec spec{0.4, 0.4, 3, 3, 6};
    coord.build_sub_models(spec);

    REQUIRE(coord.sub_models().size() == 2);
    CHECK(coord.sub_models()[0].parent_element_id == 0);
    CHECK(coord.sub_models()[1].parent_element_id == 1);

    // Each sub-model: (3+1)*(3+1)*(6+1) = 4*4*7 = 112 nodes
    CHECK(coord.sub_models()[0].grid.num_nodes() == 4 * 4 * 7);
    CHECK(coord.sub_models()[1].grid.num_nodes() == 4 * 4 * 7);
}


// =============================================================================
//  Report statistics
// =============================================================================

TEST_CASE("report statistics") {
    fall_n::fe2::MultiscaleCoordinator coord;

    coord.add_critical_element(make_beam_kinematics(
        10, 0.0, 1.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.005, 0.0), Eigen::Vector3d::Zero()));

    fall_n::fe2::SubModelSpec spec{0.2, 0.2, 2, 2, 2};
    coord.build_sub_models(spec);

    auto r = coord.report();
    CHECK(r.num_elements == 1);
    CHECK(r.num_sub_models == 1);
    CHECK(r.total_nodes == 3 * 3 * 3);
    CHECK(r.total_elements == 2 * 2 * 2);
    CHECK(r.max_displacement > 0.0);
    CHECK(r.mean_displacement >= 0.0);
    CHECK(r.max_displacement >= r.mean_displacement);
}


// =============================================================================
//  Clear and rebuild
// =============================================================================

TEST_CASE("clear and rebuild") {
    fall_n::fe2::MultiscaleCoordinator coord;

    coord.add_critical_element(make_beam_kinematics(
        0, 0.0, 1.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.001, 0.0, 0.0), Eigen::Vector3d::Zero()));

    fall_n::fe2::SubModelSpec spec{0.2, 0.2, 2, 2, 2};
    coord.build_sub_models(spec);
    CHECK(coord.sub_models().size() == 1);

    // Clear and add different elements
    coord.clear();
    CHECK(coord.num_critical() == 0);
    CHECK(coord.sub_models().empty());
    CHECK(!coord.is_built());

    // Add two elements and rebuild
    coord.add_critical_element(make_beam_kinematics(
        5, 0.0, 2.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.001, 0.0), Eigen::Vector3d::Zero()));
    coord.add_critical_element(make_beam_kinematics(
        6, 2.0, 4.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.002, 0.0), Eigen::Vector3d::Zero()));

    coord.build_sub_models(spec);
    CHECK(coord.sub_models().size() == 2);
    CHECK(coord.is_built());
}


// =============================================================================
//  Zero-displacement element
// =============================================================================

TEST_CASE("zero-displacement element gives zero boundary displacements") {
    fall_n::fe2::MultiscaleCoordinator coord;

    // Both ends zero displacement / rotation
    coord.add_critical_element(make_beam_kinematics(
        0, 0.0, 1.5,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()));

    fall_n::fe2::SubModelSpec spec{0.3, 0.3, 2, 2, 3};
    coord.build_sub_models(spec);

    const auto& sub = coord.sub_models()[0];

    // All BCs should be zero
    double max_bc = 0.0;
    for (const auto& [id, u] : sub.bc_min_z)
        max_bc = std::max(max_bc, u.norm());
    for (const auto& [id, u] : sub.bc_max_z)
        max_bc = std::max(max_bc, u.norm());

    CHECK(max_bc < tol);

    auto r = coord.report();
    CHECK(r.max_displacement < tol);
}


// =============================================================================
//  Mixed state — one deformed, one undeformed
// =============================================================================

TEST_CASE("mixed deformed and undeformed elements") {
    fall_n::fe2::MultiscaleCoordinator coord;

    // Element 0: undeformed
    coord.add_critical_element(make_beam_kinematics(
        0, 0.0, 1.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()));

    // Element 1: deformed with bending
    coord.add_critical_element(make_beam_kinematics(
        1, 1.0, 2.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.01, 0.0), Eigen::Vector3d(0.0, 0.0, 0.005)));

    fall_n::fe2::SubModelSpec spec{0.3, 0.5, 2, 2, 3};
    coord.build_sub_models(spec);

    // Sub-model 0 BCs: all zero
    double max_0 = 0.0;
    for (const auto& [id, u] : coord.sub_models()[0].bc_min_z)
        max_0 = std::max(max_0, u.norm());
    for (const auto& [id, u] : coord.sub_models()[0].bc_max_z)
        max_0 = std::max(max_0, u.norm());
    CHECK(max_0 < tol);

    // Sub-model 1 BCs: non-zero at end B
    double max_1B = 0.0;
    for (const auto& [id, u] : coord.sub_models()[1].bc_max_z)
        max_1B = std::max(max_1B, u.norm());
    CHECK(max_1B > tol);

    // Sub-model 1 end A: zero (kin_A has zero displacement)
    double max_1A = 0.0;
    for (const auto& [id, u] : coord.sub_models()[1].bc_min_z)
        max_1A = std::max(max_1A, u.norm());
    CHECK(max_1A < tol);
}


// =============================================================================
//  Rotated beam — non-axis-aligned
// =============================================================================

TEST_CASE("rotated beam element") {
    fall_n::fe2::MultiscaleCoordinator coord;

    // Beam along global Y (from (0,0,0) to (0,3,0)), up = global Z
    fall_n::fe2::ElementKinematics ek;
    ek.element_id = 99;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {0.0, 3.0, 0.0};
    ek.up_direction = {0.0, 0.0, 1.0};

    // R maps global→local: beam axis (global Y) → local X
    // local x = global Y, local y = global Z, local z = -global X
    // (depends on the cross product convention of mesh::BoxSpec::along)
    // A general R consistent with up=Z, axis=Y
    Eigen::Matrix3d Rt;  // R^T: local→global
    Rt.col(0) = Eigen::Vector3d(0.0, 1.0, 0.0);   // local x → global Y
    Rt.col(1) = Eigen::Vector3d(0.0, 0.0, 1.0);   // local y → global Z
    Rt.col(2) = Eigen::Vector3d(1.0, 0.0, 0.0);   // local z → global X
    Eigen::Matrix3d R = Rt.transpose();

    // End A: zero
    ek.kin_A.centroid = Eigen::Vector3d(0.0, 0.0, 0.0);
    ek.kin_A.R = R;
    ek.kin_A.u_local = Eigen::Vector3d::Zero();
    ek.kin_A.theta_local = Eigen::Vector3d::Zero();
    ek.kin_A.E = 200.0;  ek.kin_A.G = 80.0;  ek.kin_A.nu = 0.25;

    // End B: axial displacement (u_local_x = 0.002)
    ek.kin_B.centroid = Eigen::Vector3d(0.0, 3.0, 0.0);
    ek.kin_B.R = R;
    ek.kin_B.u_local = Eigen::Vector3d(0.002, 0.0, 0.0);
    ek.kin_B.theta_local = Eigen::Vector3d::Zero();
    ek.kin_B.E = 200.0;  ek.kin_B.G = 80.0;  ek.kin_B.nu = 0.25;

    coord.add_critical_element(std::move(ek));

    fall_n::fe2::SubModelSpec spec{0.3, 0.3, 2, 2, 4};
    coord.build_sub_models(spec);

    REQUIRE(coord.sub_models().size() == 1);

    // End A: zero BCs
    double max_A = 0.0;
    for (const auto& [id, u] : coord.sub_models()[0].bc_min_z)
        max_A = std::max(max_A, u.norm());
    CHECK(max_A < tol);

    // End B: uniform axial displacement
    // u_local = (0.002, 0, 0), u_global = R^T * u_local
    Eigen::Vector3d u_global_expected = Rt * Eigen::Vector3d(0.002, 0.0, 0.0);
    bool all_match = true;
    for (const auto& [id, u] : coord.sub_models()[0].bc_max_z) {
        if ((u - u_global_expected).norm() > 1e-8) {
            all_match = false;
            break;
        }
    }
    CHECK(all_match);

    // Expected: u_global = (0, 0.002, 0) since local x = global Y
    CHECK(std::abs(u_global_expected[1] - 0.002) < tol);
}

// =============================================================================
//  Distinct local-site IDs for repeated parent elements
// =============================================================================

TEST_CASE("repeated parent elements keep distinct local site ids") {
    fall_n::fe2::MultiscaleCoordinator coord;

    auto fixed_site = make_beam_kinematics(
        42, 0.0, 2.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.002, 0.0), Eigen::Vector3d::Zero());
    fixed_site.local_site_index = 7;
    fixed_site.site_z_over_l = 0.05;
    coord.add_critical_element(std::move(fixed_site));

    auto loaded_site = make_beam_kinematics(
        42, 0.0, 2.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.002, 0.0), Eigen::Vector3d::Zero());
    loaded_site.local_site_index = 8;
    loaded_site.site_z_over_l = 0.95;
    coord.add_critical_element(std::move(loaded_site));

    fall_n::fe2::SubModelSpec spec{0.3, 0.3, 1, 1, 2};
    coord.build_sub_models(spec);

    // two sub-models for one parent element, each with its own site id and z/L
    REQUIRE(coord.sub_models().size() == 2);
    CHECK(coord.sub_models()[0].parent_element_id == 42);
    CHECK(coord.sub_models()[1].parent_element_id == 42);
    CHECK(coord.sub_models()[0].vtk_site_id() == 7);
    CHECK(coord.sub_models()[1].vtk_site_id() == 8);
    CHECK(std::abs(coord.sub_models()[0].site_z_over_l - 0.05) < tol);
    CHECK(std::abs(coord.sub_models()[1].site_z_over_l - 0.95) < tol);
}


// =============================================================================
//  Longitudinal bias is passed to continuum prismatic meshes
// =============================================================================

TEST_CASE("longitudinal bias reaches the prismatic mesh") {
    fall_n::fe2::MultiscaleCoordinator coord;
    auto ek = make_beam_kinematics(
        24, 0.0, 2.0,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
        Eigen::Vector3d(0.0, 0.002, 0.0), Eigen::Vector3d::Zero());
    coord.add_critical_element(std::move(ek));

    fall_n::fe2::SubModelSpec spec{0.3, 0.3, 1, 1, 4};
    spec.longitudinal_bias_power = 2.0;
    spec.longitudinal_bias_location =
        fall_n::mesh::BiasEnd::both;
    coord.build_sub_models(spec);

    const auto& grid = coord.sub_models()[0].grid;
    CHECK(grid.longitudinal_bias_location ==
              fall_n::mesh::BiasEnd::both);
    CHECK(std::abs(grid.longitudinal_bias_power - 2.0) < tol);
    // a linear 4-element mesh stores 5 longitudinal coordinates
    REQUIRE(grid.z_coordinates.size() == 5);
    // the spacing near both ends is refined relative to a uniform mesh
    CHECK(grid.z_coordinates[1] < 0.5);
    CHECK(grid.z_coordinates[3] > 1.5);
}
