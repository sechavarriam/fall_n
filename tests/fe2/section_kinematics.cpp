// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the kinematic bridge from Timoshenko beam section kinematics to a continuum
// (hex) local model: section displacement, stress and strain fields, projection of global
// points, and boundary displacements on prismatic meshes, in aligned and rotated frames.

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include <array>
#include <algorithm>
#include <cstddef>
#include <utility>

#include <petsc.h>
#include <Eigen/Dense>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/rc/sections.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr double tol = 1e-10;

// =============================================================================
//  Pure translation gives a uniform displacement on the section
// =============================================================================
//
//  If the beam centroid displaces by (ux, 0, 0) with zero rotation,
//  every point in the section should have the same displacement.

TEST_CASE("pure translation gives a uniform section displacement")
{
    fall_n::fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d{5.0, 0.0, 0.0};
    kin.R = Eigen::Matrix3d::Identity();           // beam axis = global x
    kin.u_local = Eigen::Vector3d{0.01, 0.0, 0.0}; // axial displacement
    kin.theta_local = Eigen::Vector3d::Zero();

    // At any (y,z), displacement should be the same
    auto u_00 = fall_n::fe2::displacement_at(kin, 0.0, 0.0);
    auto u_10 = fall_n::fe2::displacement_at(kin, 0.1, 0.0);
    auto u_01 = fall_n::fe2::displacement_at(kin, 0.0, 0.1);
    auto u_11 = fall_n::fe2::displacement_at(kin, 0.1, 0.1);

    CHECK((u_00 - u_10).norm() < tol);
    CHECK((u_00 - u_01).norm() < tol);
    CHECK((u_00 - u_11).norm() < tol);
    CHECK(std::abs(u_00[0] - 0.01) < tol); // u_x = 0.01 (global x)
    CHECK(std::abs(u_00[1]) < tol);
    CHECK(std::abs(u_00[2]) < tol);
}

// =============================================================================
//  Pure bending gives a linear displacement distribution
// =============================================================================
//
//  With θ_local = (0, 0, θz), the section displacement is
//      u_local(y,z) = u_c + θ × (0,y,z) = u_c + (-θz·y, 0, 0),
//  so rotation about z causes axial displacement proportional to -y.

TEST_CASE("pure bending gives a linear section displacement")
{
    fall_n::fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d::Zero();
    kin.R = Eigen::Matrix3d::Identity();
    kin.u_local = Eigen::Vector3d::Zero();
    kin.theta_local = Eigen::Vector3d{0.0, 0.0, 0.01}; // rotation about z

    // At centroid (0,0): no displacement
    auto u_center = fall_n::fe2::displacement_at(kin, 0.0, 0.0);
    CHECK(u_center.norm() < tol);

    // At y=+0.5: u_x = -θz·y = -0.005
    auto u_top = fall_n::fe2::displacement_at(kin, 0.5, 0.0);
    CHECK(std::abs(u_top[0] - (-0.005)) < tol);

    // At y=-0.5: u_x = +0.005
    auto u_bot = fall_n::fe2::displacement_at(kin, -0.5, 0.0);
    CHECK(std::abs(u_bot[0] - 0.005) < tol);

    // Antisymmetric about the centroid: u_top + u_bot ~ 0
    CHECK((u_top + u_bot).norm() < tol);
}

// =============================================================================
//  Stress reconstruction
// =============================================================================
//
//  Given axial strain ε₀ and curvature κ_y:
//      ε_xx(y,z) = ε₀ − z·κ_y
//      σ_xx = E·ε_xx

TEST_CASE("stress and strain reconstruction on the section")
{
    fall_n::fe2::SectionKinematics kin;
    kin.E = 200.0;
    kin.G = 80.0;
    kin.nu = 0.25;
    kin.eps_0 = 0.001;   // 0.1% axial strain
    kin.kappa_y = 0.002; // curvature about y
    kin.kappa_z = 0.0;
    kin.gamma_y = 0.0005; // shear
    kin.gamma_z = 0.0;

    // At (y=0, z=0): σ_xx = E·ε₀ and τ_xy = G·γ_y
    auto sig_00 = fall_n::fe2::stress_at(kin, 0.0, 0.0);
    CHECK(std::abs(sig_00[0] - 200.0 * 0.001) < tol);
    CHECK(std::abs(sig_00[3] - 80.0 * 0.0005) < tol);

    // At (y=0, z=+0.1): ε_xx = 0.001 - 0.1*0.002 = 0.0008, σ_xx linear in z
    auto sig_z1 = fall_n::fe2::stress_at(kin, 0.0, 0.1);
    double expected_eps = 0.001 - 0.1 * 0.002;
    CHECK(std::abs(sig_z1[0] - 200.0 * expected_eps) < tol);

    // Strain reconstruction at the centroid: ε_xx = ε₀, γ_xy = γ_y
    auto eps_00 = fall_n::fe2::strain_at(kin, 0.0, 0.0);
    CHECK(std::abs(eps_00[0] - 0.001) < tol);
    CHECK(std::abs(eps_00[3] - 0.0005) < tol);

    // σ_yy, σ_zz, τ_yz = 0 (beam theory)
    CHECK(std::abs(sig_00[1]) < tol);
    CHECK(std::abs(sig_00[2]) < tol);
    CHECK(std::abs(sig_00[5]) < tol);
}

// =============================================================================
//  fe2::displacement_at projects correctly
// =============================================================================

TEST_CASE("displacement at a global point projects onto the section")
{
    // Beam at (1,0,0) with local frame = identity (beam axis = global X)
    // and rotation θ_z = 0.01
    fall_n::fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d{1.0, 0.0, 0.0};
    kin.R = Eigen::Matrix3d::Identity();
    kin.u_local = Eigen::Vector3d{0.0, 0.002, 0.0}; // transverse displacement
    kin.theta_local = Eigen::Vector3d{0.0, 0.0, 0.01};

    // Point at (1.0, 0.3, 0.0) — offset in global y = local y = +0.3
    Eigen::Vector3d P{1.0, 0.3, 0.0};
    auto u_gp = fall_n::fe2::displacement_at(kin, P);

    // Should equal fe2::displacement_at(kin, 0.3, 0.0)
    auto u_ref = fall_n::fe2::displacement_at(kin, 0.3, 0.0);
    CHECK((u_gp - u_ref).norm() < tol);
}

// =============================================================================
//  fe2::boundary_values maps to continuum nodes
// =============================================================================

TEST_CASE("boundary displacements map to continuum nodes")
{
    // Create a small prismatic mesh: 2×2×1 (4 nodes on each z-face)
    fall_n::mesh::BoxSpec pspec{.width = 0.4,
                                .height = 0.6,
                                .length = 1.0,
                                .num_cells_x = 2,
                                .num_cells_y = 2,
                                .num_cells_z = 1,
                                .origin = {0.0, 0.0, 0.5}, // centred at z=0.5 → z in [0, 1]
                                .e_x = {1.0, 0.0, 0.0},
                                .e_y = {0.0, 1.0, 0.0},
                                .e_z = {0.0, 0.0, 1.0}};
    auto [domain, grid] = fall_n::mesh::make_box(pspec);

    // Beam section kinematics at z=0 face
    fall_n::fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d{0.0, 0.0, 0.0}; // at z=0
    kin.R = Eigen::Matrix3d{
        {0, 0, 1}, // local x = global z (beam axis)
        {1, 0, 0}, // local y = global x
        {0, 1, 0}  // local z = global y
    };
    kin.u_local = Eigen::Vector3d{0.001, 0.0, 0.0}; // axial (along z)
    kin.theta_local = Eigen::Vector3d::Zero();

    auto face_min = grid.face_nodes(fall_n::mesh::BoxFace::z_min);
    auto bcs = fall_n::fe2::boundary_values(kin, domain, face_min);

    // one BC per boundary node
    REQUIRE(bcs.size() == face_min.size());

    // Pure translation → all nodes should have same displacement
    bool all_equal = true;
    for (std::size_t i = 1; i < bcs.size(); ++i) {
        if ((bcs[i].second - bcs[0].second).norm() > tol) {
            all_equal = false;
            break;
        }
    }
    CHECK(all_equal);

    // Displacement should be (0, 0, 0.001) in global frame
    // because u_local = (0.001, 0, 0) and R^T maps local x to global z
    const auto u_expected = kin.R.transpose() * kin.u_local;
    CHECK((bcs[0].second - u_expected).norm() < tol);
}

// =============================================================================
//  Local-model pipeline: prismatic mesh + boundary BCs
// =============================================================================
//
//  Exercises the composition of a beam block:
//    BoxSpec::along → make_box → fe2::boundary_values
//  using manually constructed SectionKinematics (no real beam solve).
//
//  Beam: cantilever along global X, L=2, section 0.3×0.5.
//  Clamped end (A, x=0) has zero displacement.
//  Free end   (B, x=2) has transverse displacement and rotation.

TEST_CASE("BoxSpec::along lays the box on the beam axis")
{
    using fall_n::mesh::BoxSpec;
    using fall_n::mesh::Hex;
    const std::array<double, 3> a{1.0, 2.0, 3.0};
    const std::array<double, 3> b{5.0, 2.0, 3.0}; // axis along +X, length 4
    const std::array<double, 3> up{0.0, 1.0, 0.0};

    const BoxSpec box = BoxSpec::along(a, b, up,
                                       {.width = 0.3,
                                        .height = 0.5,
                                        .num_cells_x = 2,
                                        .num_cells_y = 3,
                                        .num_cells_z = 4,
                                        .hex = Hex::hex27,
                                        .bias_power = 1.5,
                                        .group = "core"});

    // e_z = (b - a)/|b - a|, e_x = up x e_z, e_y = e_z x e_x
    CHECK(box.length == doctest::Approx(4.0));
    CHECK(box.origin == a);
    CHECK(box.e_z == std::array<double, 3>{1.0, 0.0, 0.0});
    CHECK(box.e_x == std::array<double, 3>{0.0, 0.0, -1.0});
    CHECK(box.e_y == std::array<double, 3>{0.0, 1.0, 0.0});
    // the section and the mesh come from the argument unchanged
    CHECK(box.width == 0.3);
    CHECK(box.height == 0.5);
    CHECK(box.num_cells_x == 2);
    CHECK(box.num_cells_y == 3);
    CHECK(box.num_cells_z == 4);
    CHECK(box.hex == Hex::hex27);
    CHECK(box.bias_power == 1.5);
    CHECK(box.group == "core");

    // degenerate input throws instead of returning a frame of NaN
    CHECK_THROWS_KIND(
        (void)BoxSpec::along(
            a, a, up,
            {.width = 0.3, .height = 0.5, .num_cells_x = 1, .num_cells_y = 1, .num_cells_z = 1}),
        fall_n::ErrorKind::input);
    CHECK_THROWS_KIND(
        (void)BoxSpec::along(
            a, b, {2.0, 0.0, 0.0},
            {.width = 0.3, .height = 0.5, .num_cells_x = 1, .num_cells_y = 1, .num_cells_z = 1}),
        fall_n::ErrorKind::input);
    // a box whose length was never set is rejected by make_box
    CHECK_THROWS_KIND(
        (void)fall_n::mesh::make_box(
            {.width = 0.3, .height = 0.5, .num_cells_x = 1, .num_cells_y = 1, .num_cells_z = 1}),
        fall_n::ErrorKind::input);
}

TEST_CASE("local model pipeline builds the mesh and boundary displacements")
{
    const double b = 0.3; // section width  (y-direction in beam local)
    const double h = 0.5; // section height (z-direction in beam local)
    const double L = 2.0;

    // Beam endpoints
    std::array<double, 3> A{0.0, 0.0, 0.0};
    std::array<double, 3> B{L, 0.0, 0.0};
    std::array<double, 3> up{0.0, 1.0, 0.0}; // local y = global Y

    // Create prismatic hex mesh aligned to the beam
    auto pspec = fall_n::mesh::BoxSpec::along(
        A, B, up, {.width = b, .height = h, .num_cells_x = 2, .num_cells_y = 2, .num_cells_z = 4});
    auto [domain, grid] = fall_n::mesh::make_box(pspec);

    CHECK(grid.num_nodes() == 3 * 3 * 5);
    CHECK(grid.num_cells() == 2 * 2 * 4);

    // Beam R matrix: beam axis = global X → local x = global X
    // R maps global→local, so R = I for an axis-aligned beam
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();

    // Clamped end kinematics (ξ=-1 → z=0 face): zero displacement
    fall_n::fe2::SectionKinematics kin_A;
    kin_A.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    kin_A.R = R;
    kin_A.u_local = Eigen::Vector3d::Zero();
    kin_A.theta_local = Eigen::Vector3d::Zero();
    kin_A.E = 200.0;
    kin_A.G = 80.0;
    kin_A.nu = 0.25;

    // Free end kinematics (ξ=+1 → z=L face): transverse + rotation
    fall_n::fe2::SectionKinematics kin_B;
    kin_B.centroid = Eigen::Vector3d{L, 0.0, 0.0};
    kin_B.R = R;
    kin_B.u_local = Eigen::Vector3d{0.0, 0.005, 0.0};     // transverse
    kin_B.theta_local = Eigen::Vector3d{0.0, 0.0, 0.002}; // rotation about z
    kin_B.E = 200.0;
    kin_B.G = 80.0;
    kin_B.nu = 0.25;

    // Compute boundary displacements at both faces
    auto face_min = grid.face_nodes(fall_n::mesh::BoxFace::z_min);
    auto face_max = grid.face_nodes(fall_n::mesh::BoxFace::z_max);

    auto bc_A = fall_n::fe2::boundary_values(kin_A, domain, face_min);
    auto bc_B = fall_n::fe2::boundary_values(kin_B, domain, face_max);

    CHECK(!bc_A.empty());
    CHECK(!bc_B.empty());
    CHECK(bc_A.size() == face_min.size());
    CHECK(bc_B.size() == face_max.size());

    // Clamped end: all BCs should be zero
    double max_bc_A = 0.0;
    for (const auto& [id, u] : bc_A)
        max_bc_A = std::max(max_bc_A, u.norm());
    CHECK(max_bc_A < tol);

    // Free end: BCs should be non-zero (has rotation → linear variation)
    double max_bc_B = 0.0;
    for (const auto& [id, u] : bc_B)
        max_bc_B = std::max(max_bc_B, u.norm());
    CHECK(max_bc_B > tol);

    // Free end centroid node displacement = R^T * u_local = (0, 0.005, 0),
    // the rotation adds an axial component proportional to the y offset,
    // so at least one BC differs from the centroid value.
    Eigen::Vector3d u_cent = R.transpose() * kin_B.u_local;
    bool has_variation = false;
    for (const auto& [id, u] : bc_B) {
        if ((u - u_cent).norm() > tol) {
            has_variation = true;
            break;
        }
    }
    CHECK(has_variation);
}

// =============================================================================
//  Rotated beam: field transfer in a non-axis-aligned frame
// =============================================================================

TEST_CASE("field transfer in a rotated beam frame")
{
    // Beam with rotation: local x = (1,1,0)/√2, local y = (-1,1,0)/√2, local z = (0,0,1)
    fall_n::fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d{1.0, 1.0, 0.0};

    // R maps global → local: R * v_global = v_local
    // If local axes in global are:
    //   e_x_local = (1,1,0)/√2  (beam axis)
    //   e_y_local = (-1,1,0)/√2
    //   e_z_local = (0,0,1)
    // Then R^T = [e_x_local | e_y_local | e_z_local]
    // So R = (R^T)^T
    const double s2 = 1.0 / std::sqrt(2.0);
    Eigen::Matrix3d Rt;
    Rt.col(0) = Eigen::Vector3d{s2, s2, 0.0};   // local x in global
    Rt.col(1) = Eigen::Vector3d{-s2, s2, 0.0};  // local y in global
    Rt.col(2) = Eigen::Vector3d{0.0, 0.0, 1.0}; // local z in global
    kin.R = Rt.transpose();                     // R maps global → local

    // Pure axial displacement in beam local frame
    kin.u_local = Eigen::Vector3d{0.01, 0.0, 0.0};
    kin.theta_local = Eigen::Vector3d::Zero();

    // At centroid, global displacement = R^T * (0.01, 0, 0)
    auto u_cent = fall_n::fe2::displacement_at(kin, 0.0, 0.0);
    Eigen::Vector3d expected = Rt * Eigen::Vector3d{0.01, 0.0, 0.0};
    CHECK((u_cent - expected).norm() < tol);

    // A point offset by 0.1 in local y → global direction (-s2, s2, 0)*0.1
    Eigen::Vector3d P_global = kin.centroid + 0.1 * Rt.col(1);
    auto u_gp = fall_n::fe2::displacement_at(kin, P_global);
    auto u_ref = fall_n::fe2::displacement_at(kin, 0.1, 0.0);
    CHECK((u_gp - u_ref).norm() < tol);

    // With rotation θ about local z: u_x_local = -θz*y
    kin.theta_local = Eigen::Vector3d{0.0, 0.0, 0.005};
    auto u_off = fall_n::fe2::displacement_at(kin, 0.2, 0.0);
    // Expected: u_local = (0.01 - 0.005*0.2, 0, 0) = (0.009, 0, 0)
    // u_global = R^T * (0.009, 0, 0)
    Eigen::Vector3d exp2 = Rt * Eigen::Vector3d{0.009, 0.0, 0.0};
    CHECK((u_off - exp2).norm() < tol);
}

// =============================================================================
//  Section moduli of the extracted kinematics
// =============================================================================
//
//  In a section of one isotropic material E and G are the moduli of that material and
//  ν = E/(2G) − 1. In a section of concrete and steel E = Σ E_f A_f / A mixes both materials
//  while G is the modulus of the concrete, so the same expression is not a Poisson's ratio:
//  here it would give 0.39 for a concrete with ν = 0.2. No value is derived then.

TEST_CASE("section kinematics take E and G from the section and derive nu for one material only")
{
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0}, n1{1, 2.0, 0.0, 0.0};
    fall_n::mesh::Lagrange<3, 2> segment{std::array<fall_n::Node<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<2> rule;
    fall_n::mesh::Cell<3> cell{segment, rule};
    cell.set_plex_id(0);
    Eigen::Vector<double, 12> u = Eigen::Vector<double, 12>::Zero();
    u[6] = 0.002;

    const double nu = 0.25, E = 200.0, G = E / (2.0 * (1.0 + nu));
    fall_n::mat::ElasticSection3D elastic{{.E = E,
                                           .G = G,
                                           .A = 0.5,
                                           .Iy = 0.2,
                                           .Iz = 0.3,
                                           .J = 0.1,
                                           .ky = 5.0 / 6.0,
                                           .kz = 5.0 / 6.0}};
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3> one_material{
        &cell, fall_n::Material<fall_n::mat::Timoshenko3D>{elastic}};
    const auto homogeneous = fall_n::fe2::sample_section(one_material, u, 0.0);
    CHECK(std::abs(homogeneous.E - E) < tol);
    CHECK(std::abs(homogeneous.G - G) < tol);
    CHECK(std::abs(homogeneous.nu - nu) < tol);

    // Concrete and steel with E_s = 8 E_c on 1/43 of the concrete area: E/E_c = 51/44.
    const double Ec = 30000.0, Gc = Ec / 2.4, Ac = 0.43, As = 0.01, Es = 8.0 * Ec;
    const std::vector<fall_n::mat::SectionFiber<fall_n::mat::AxialFibers>> fibers{
        {.place = {.y = 0.0, .z = 0.1, .area = Ac},
         .material = fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{Ec}}},
        {.place = {.y = 0.1, .z = 0.0, .area = As},
         .material = fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{Es}}}};
    const fall_n::mat::SectionLayout<fall_n::mat::Timoshenko3D, fall_n::mat::ShearTorsion,
                                     fall_n::mat::AxialFibers>
        section{{.G = Gc, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 0.1}, fibers};
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3> composite{
        &cell, fall_n::mat::Prototype<fall_n::mat::Timoshenko3D>{section}};
    const auto mixed = fall_n::fe2::sample_section(composite, u, 0.0);
    const double E_mean = (Ec * Ac + Es * As) / (Ac + As);
    CHECK(std::abs(mixed.E - E_mean) < 1e-9 * E_mean);
    CHECK(std::abs(mixed.G - Gc) < tol);
    CHECK(mixed.nu == 0.0);
    // The elastic axial stress integrates to N = EA ε₀.
    const double N = composite.point_resultants(0, u)[0];
    CHECK(std::abs(fall_n::fe2::stress_at(mixed, 0.0, 0.0)[0] * (Ac + As) - N) <
          1e-9 * std::abs(N));
}

TEST_CASE("the stress of a point takes its axial part from the law of the nearest fiber")
{
    // Concrete at (0, 0.1) and steel at (0.1, 0), both elastic, in a set of two sections.
    const double Ec = 30000.0, Es = 240000.0, Gc = Ec / 2.4;
    using Section = fall_n::mat::SectionLayout<fall_n::mat::Timoshenko3D, fall_n::mat::ShearTorsion,
                                               fall_n::mat::AxialFibers>;
    using Fibers = std::vector<fall_n::mat::SectionFiber<fall_n::mat::AxialFibers>>;
    const Fibers fibers{{.place = {.y = 0.0, .z = 0.1, .area = 0.43},
                         .material = fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{Ec}}},
                        {.place = {.y = 0.1, .z = 0.0, .area = 0.01},
                         .material = fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{Es}}}};
    const auto sections = Section{{.G = Gc}, fibers}.points(2, fall_n::mat::AnyRef{});

    fall_n::fe2::SectionKinematics kin;
    kin.E = 1.0; // read only by a section without fibers
    kin.G = Gc;
    kin.eps_0 = 1.0e-4;
    kin.kappa_y = 2.0e-3;
    kin.kappa_z = -1.0e-3;
    kin.gamma_y = 3.0e-4;
    kin.gamma_z = -2.0e-4;
    const auto strain = [&kin](double y, double z) {
        return kin.eps_0 - z * kin.kappa_y + y * kin.kappa_z;
    };
    const auto close = [](double value, double expected) {
        return std::abs(value - expected) <= 1.0e-12 * std::abs(expected);
    };

    // The law of the nearest fiber answers at the strain of the point, not at its own.
    const auto by_concrete = fall_n::fe2::reconstruct_3d_stress(kin, sections, 1, 0.01, 0.09);
    CHECK(close(by_concrete[0], Ec * strain(0.01, 0.09)));
    const auto by_steel = fall_n::fe2::reconstruct_3d_stress(kin, sections, 0, 0.09, 0.01);
    CHECK(close(by_steel[0], Es * strain(0.09, 0.01)));

    // Shear stays elastic and the other components are zero.
    CHECK(by_steel[3] == kin.G * kin.gamma_y);
    CHECK(by_steel[4] == kin.G * kin.gamma_z);
    CHECK(by_steel[1] == 0.0);
    CHECK(by_steel[2] == 0.0);
    CHECK(by_steel[5] == 0.0);

    // A section without fibers answers with E ε.
    const auto bare = Section{{.G = Gc}, Fibers{}}.points(1, fall_n::mat::AnyRef{});
    kin.E = 123.0;
    CHECK(fall_n::fe2::reconstruct_3d_stress(kin, bare, 0, 0.0, 0.0)[0] == 123.0 * kin.eps_0);
}
