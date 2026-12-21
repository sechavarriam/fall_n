// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for node selectors, per-DOF and selector-based constraints, non-zero prescribed
// values in LinearAnalysis, and ModelState capture.
//
// The constraint, solve and capture cases read the Gmsh mesh tests/data/beam_box.msh
// (30 x 6 x 3 Hex8, generated from beam_box.geo); the prescribed-field case builds its own
// block with mesh::make_box.

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/msh/DomainBuilder.hh>

#include <fall_n/bc/selector.hh>
#include <fall_n/Model.hh>
#include <fall_n/mesh/box.hh>

#include "doctest.h"
#include "paths.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>

namespace {

constexpr bool approx(double a, double b, double tol = 1e-10)
{
    return std::abs(a - b) <= tol;
}

// ─── Constants ───────────────────────────────────────────────────────────────

const std::string mesh_file = fall_n::test::data("beam_box.msh").string();

constexpr std::size_t dim = 3;

// Material
constexpr double E_mod = 200.0;
constexpr double nu = 0.3;

// Geometry: beam [0,10] × [0,0.4] × [0,0.8]
constexpr double x_fixed = 0.0;
constexpr double x_tip = 10.0;

using BeamModel =
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;

// Largest |u_i| over the local solution vector.
template <typename ModelType>
double max_abs_displacement(ModelType& M)
{
    const PetscScalar* arr;
    PetscInt n;
    VecGetLocalSize(M.displacement(), &n);
    VecGetArrayRead(M.displacement(), &arr);
    double mx = 0.0;
    for (PetscInt i = 0; i < n; ++i)
        mx = std::max(mx, std::abs(arr[i]));
    VecRestoreArrayRead(M.displacement(), &arr);
    return mx;
}

// First node on the x = x_fixed plane, or node 0 if none.
std::size_t first_fixed_node(const fall_n::Domain<dim>& D)
{
    std::size_t nid = 0;
    for (const auto& node : D.nodes()) {
        if (std::abs(node.coord(0) - x_fixed) < 1e-6) {
            nid = node.id();
            break;
        }
    }
    return nid;
}

} // namespace

// =============================================================================
//  NodeSelector (no mesh required)
// =============================================================================

TEST_CASE("plane selector")
{
    fall_n::Node<3> n1{0, 0.0, 1.0, 2.0};
    fall_n::Node<3> n2{1, 5.0, 1.0, 2.0};
    fall_n::Node<3> n3{2, 0.0, 3.0, 2.0};

    fall_n::bc::OnPlane sel{0, 0.0}; // x = 0 plane

    CHECK(sel(n1) == true);
    CHECK(sel(n2) == false);
    CHECK(sel(n3) == true);
}

TEST_CASE("plane selector tolerance")
{
    fall_n::Node<3> n1{0, 1e-7, 0.0, 0.0}; // within default tol (1e-6)
    fall_n::Node<3> n2{0, 2e-6, 0.0, 0.0}; // outside default tol

    fall_n::bc::OnPlane sel{0, 0.0};

    CHECK(sel(n1) == true);
    CHECK(sel(n2) == false);

    // A tight custom tolerance rejects 1e-7.
    fall_n::bc::OnPlane tight{0, 0.0, 1e-8};
    CHECK(tight(n1) == false);
}

TEST_CASE("plane selector on each axis")
{
    fall_n::Node<3> n{0, 1.0, 2.0, 3.0};

    CHECK(fall_n::bc::OnPlane{0, 1.0}(n) == true);
    CHECK(fall_n::bc::OnPlane{1, 2.0}(n) == true);
    CHECK(fall_n::bc::OnPlane{2, 3.0}(n) == true);
    CHECK(fall_n::bc::OnPlane{0, 2.0}(n) == false);
}

TEST_CASE("box selector")
{
    fall_n::Node<3> inside{0, 1.0, 1.0, 1.0};
    fall_n::Node<3> outside{1, 5.0, 5.0, 5.0};
    fall_n::Node<3> corner{2, 0.0, 0.0, 0.0};
    fall_n::Node<3> edge{3, 2.0, 1.0, 0.0};

    fall_n::bc::BoxSelector<3> box{{0.0, 0.0, 0.0}, {2.0, 2.0, 2.0}};

    CHECK(box(inside) == true);
    CHECK(box(outside) == false);
    CHECK(box(corner) == true);
    CHECK(box(edge) == true);
}

TEST_CASE("sphere selector")
{
    fall_n::Node<3> center{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> on{1, 1.0, 0.0, 0.0};
    fall_n::Node<3> inside{2, 0.5, 0.5, 0.0};
    fall_n::Node<3> out{3, 1.0, 1.0, 0.0}; // sqrt(2) ≈ 1.414 > 1

    fall_n::bc::SphereSelector<3> sphere{{0.0, 0.0, 0.0}, 1.0};

    CHECK(sphere(center) == true);
    CHECK(sphere(on) == true);
    CHECK(sphere(inside) == true);
    CHECK(sphere(out) == false);
}

TEST_CASE("node id selector")
{
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::Node<3> n5{5, 5.0, 0.0, 0.0};

    fall_n::bc::Ids sel{0ul, 5ul}; // size_t literals

    CHECK(sel(n0) == true);
    CHECK(sel(n1) == false);
    CHECK(sel(n5) == true);
}

TEST_CASE("selector combinators")
{
    fall_n::Node<3> n{0, 0.0, 0.0, 0.0}; // at origin
    fall_n::Node<3> m{1, 5.0, 5.0, 5.0}; // far away

    auto on_x0 = fall_n::bc::OnPlane{0, 0.0};
    auto on_y0 = fall_n::bc::OnPlane{1, 0.0};

    // AND: both planes
    auto corner = fall_n::bc::select_both(on_x0, on_y0);
    CHECK(corner(n) == true);
    CHECK(corner(m) == false);

    // OR: either plane
    fall_n::Node<3> on_x_only{2, 0.0, 5.0, 5.0};
    auto either = fall_n::bc::select_or(on_x0, on_y0);
    CHECK(either(on_x_only) == true);
    CHECK(either(m) == false);

    // NOT
    auto not_x0 = fall_n::bc::select_not(on_x0);
    CHECK(not_x0(m) == true);
    CHECK(not_x0(n) == false);
}

TEST_CASE("lambda as a selector")
{
    fall_n::Node<3> n{0, 3.0, 4.0, 5.0};

    auto high_z = [](const auto& node) { return node.coord(2) > 4.0; };
    CHECK(high_z(n) == true);

    auto low_z = [](const auto& node) { return node.coord(2) < 2.0; };
    CHECK(low_z(n) == false);
}

TEST_CASE("two-dimensional selectors")
{
    fall_n::Node<2> n{0, 1.0, 2.0};
    fall_n::Node<2> m{1, 5.0, 5.0};

    fall_n::bc::OnPlane sel{0, 1.0};
    CHECK(sel(n) == true);
    CHECK(sel(m) == false);

    fall_n::bc::BoxSelector<2> box{{0.0, 0.0}, {3.0, 3.0}};
    CHECK(box(n) == true);
    CHECK(box(m) == false);
}

// =============================================================================
//  ModelState data structure (no PETSc objects)
// =============================================================================

TEST_CASE("ModelState data structure")
{
    fall_n::ModelState<3> s;
    CHECK(s.empty());
    CHECK(!s.has_elements());
    CHECK(s.num_nodes() == 0);
    CHECK(s.num_elements() == 0);

    s.nodes.push_back({0, {1.0, 2.0, 3.0}});
    CHECK(!s.empty());
    CHECK(s.num_nodes() == 1);

    fall_n::ModelState<3>::PointValues gp;
    gp.stress = {100.0, 200.0, 300.0, 0.0, 0.0, 0.0};
    gp.strain = {0.001, 0.002, 0.003, 0.0, 0.0, 0.0};
    s.elements.push_back({0, {gp}});
    CHECK(s.has_elements());

    // Copies are independent values.
    auto s2 = s;
    REQUIRE(s2.num_nodes() == 1);
    CHECK(s2.nodes[0].displacement[0] == 1.0);
}

// =============================================================================
//  Per-DOF constraint API (PETSc + mesh)
// =============================================================================

TEST_CASE("fix(node) replaces an earlier partial constraint")
{
    auto [D, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                  .height = 1.0,
                                                                  .length = 1.0,
                                                                  .num_cells_x = 1,
                                                                  .num_cells_y = 1,
                                                                  .num_cells_z = 1});

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
    BeamModel M{D, mat};

    M.prescribe(0, 1, 0.25);
    M.fix(0);

    CHECK(M.is_constrained(0, 0));
    CHECK(M.is_constrained(0, 1));
    CHECK(M.is_constrained(0, 2));
    CHECK(M.prescribed_value(0, 1) == 0.0);
    CHECK(M.num_constraints() == 3);
}

TEST_CASE("constrain a single DOF")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    // A node at x=0 exists in the beam mesh.
    std::size_t test_node_id = 0;
    bool found = false;
    for (const auto& node : D.nodes()) {
        if (std::abs(node.coord(0) - x_fixed) < 1e-6) {
            test_node_id = node.id();
            found = true;
            break;
        }
    }
    REQUIRE(found);

    // Constrain only DOF 0 (u_x) of this node
    M.prescribe(test_node_id, 0, 0.0);

    CHECK(M.is_constrained(test_node_id));
    CHECK(M.is_constrained(test_node_id, 0));
    CHECK(M.is_constrained(test_node_id, 1) == false);
    CHECK(M.is_constrained(test_node_id, 2) == false);
}

TEST_CASE("constrain several DOFs of one node")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    const std::size_t nid = first_fixed_node(D);

    // Constrain DOFs 0 and 2 individually, not DOF 1
    M.prescribe(nid, 0, 0.0);
    M.prescribe(nid, 2, 0.0);

    CHECK(M.is_constrained(nid, 0));
    CHECK(M.is_constrained(nid, 1) == false);
    CHECK(M.is_constrained(nid, 2));
    CHECK(M.num_constraints() == 2);
}

TEST_CASE("non-zero prescribed DOF value")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    const std::size_t nid = first_fixed_node(D);

    M.prescribe(nid, 0, 0.005); // Impose u_x = 0.005

    CHECK(approx(M.prescribed_value(nid, 0), 0.005));
    // A free DOF reports zero.
    CHECK(approx(M.prescribed_value(nid, 1), 0.0));
}

TEST_CASE("constraining a DOF again updates its value")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    const std::size_t nid = first_fixed_node(D);

    M.prescribe(nid, 0, 0.001);
    M.prescribe(nid, 0, 0.002);

    CHECK(approx(M.prescribed_value(nid, 0), 0.002));
    // One constraint, not two
    CHECK(M.num_constraints() == 1);
}

// =============================================================================
//  Selector-based constraints
// =============================================================================

TEST_CASE("constrain_dof_where on a plane")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    std::size_t n_on_plane = 0;
    for (const auto& node : D.nodes())
        if (std::abs(node.coord(0) - x_fixed) < 1e-6)
            ++n_on_plane;

    // Constrain only u_x (DOF 0) on the x=0 plane
    M.prescribe(fall_n::bc::OnPlane{0, x_fixed}, 0, 0.0);

    CHECK(M.num_constraints() == n_on_plane);

    // DOF 0 constrained, DOFs 1 and 2 free on every node of the plane
    bool all_correct = true;
    for (const auto& node : D.nodes()) {
        if (std::abs(node.coord(0) - x_fixed) < 1e-6) {
            if (!M.is_constrained(node.id(), 0))
                all_correct = false;
            if (M.is_constrained(node.id(), 1))
                all_correct = false;
            if (M.is_constrained(node.id(), 2))
                all_correct = false;
        }
    }
    CHECK(all_correct);
}

TEST_CASE("fix on a selector fixes all DOFs")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    std::size_t n_on_plane = 0;
    for (const auto& node : D.nodes())
        if (std::abs(node.coord(0) - x_fixed) < 1e-6)
            ++n_on_plane;

    // Clamp all DOFs at x=0
    M.fix(fall_n::bc::OnPlane{0, x_fixed});

    // Three constrained DOFs per node
    CHECK(M.num_constraints() == n_on_plane * 3);

    bool all_correct = true;
    for (const auto& node : D.nodes()) {
        if (std::abs(node.coord(0) - x_fixed) < 1e-6) {
            if (!M.is_constrained(node.id(), 0))
                all_correct = false;
            if (!M.is_constrained(node.id(), 1))
                all_correct = false;
            if (!M.is_constrained(node.id(), 2))
                all_correct = false;
        }
    }
    CHECK(all_correct);
}

TEST_CASE("prescribe on a selector with one value per DOF")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    // Impose u = (0.01, 0.0, -0.01) at the tip x=10
    std::array<double, 3> imposed = {0.01, 0.0, -0.01};
    M.prescribe(fall_n::bc::OnPlane{0, x_tip}, imposed);

    bool all_correct = true;
    for (const auto& node : D.nodes()) {
        if (std::abs(node.coord(0) - x_tip) < 1e-6) {
            if (!approx(M.prescribed_value(node.id(), 0), 0.01))
                all_correct = false;
            if (!approx(M.prescribed_value(node.id(), 1), 0.0))
                all_correct = false;
            if (!approx(M.prescribed_value(node.id(), 2), -0.01))
                all_correct = false;
        }
    }
    CHECK(all_correct);
}

TEST_CASE("lambda selector constraint")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    // Fix u_z (DOF 2) on the bottom face z = 0 using a lambda
    M.prescribe([](const auto& n) { return std::abs(n.coord(2)) < 1e-6; }, 2, 0.0);

    // Some nodes were constrained.
    CHECK(M.num_constraints() > 0);

    // No constraint off the bottom face
    bool bottom_only = true;
    for (const auto& node : D.nodes()) {
        if (std::abs(node.coord(2)) > 1e-6) {
            if (M.is_constrained(node.id())) {
                bottom_only = false;
                break;
            }
        }
    }
    CHECK(bottom_only);
}

TEST_CASE("composite selector constraint")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    // Fix nodes on the intersection x=0 AND y=0
    auto corner_selector =
        fall_n::bc::select_both(fall_n::bc::OnPlane{0, 0.0}, fall_n::bc::OnPlane{1, 0.0});

    M.fix(corner_selector);

    std::size_t expected = 0;
    for (const auto& node : D.nodes()) {
        if (std::abs(node.coord(0)) < 1e-6 && std::abs(node.coord(1)) < 1e-6)
            ++expected;
    }

    // Three DOFs per node
    CHECK(M.num_constraints() == expected * 3);
}

// =============================================================================
//  Full solve with roller BC (per DOF) against clamped (all DOFs)
// =============================================================================

TEST_CASE("roller support deflects more than a clamped support")
{
    // Clamped: fix all DOFs at x=0
    double max_u_clamped;
    {
        fall_n::Domain<dim> D;
        fall_n::mesh::msh::DomainBuilder b(mesh_file, D);
        fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
        fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
        BeamModel M{D, mat};

        M.fix(fall_n::bc::OnPlane{0, x_fixed});
        M.setup();

        D.add_plane_faces("Load", 0, x_tip);
        M.apply_surface_traction("Load", 0.0, 0.05, -0.05);

        fall_n::LinearAnalysis solver{M};
        solver.solve();

        max_u_clamped = max_abs_displacement(M);
    }

    // Roller: fix only u_x at x=0
    double max_u_roller;
    {
        fall_n::Domain<dim> D;
        fall_n::mesh::msh::DomainBuilder b(mesh_file, D);
        fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
        fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
        BeamModel M{D, mat};

        M.prescribe(fall_n::bc::OnPlane{0, x_fixed}, 0, 0.0);
        // Remove rigid body modes: fix u_y and u_z at the origin ...
        auto at_origin = fall_n::bc::select_both(
            fall_n::bc::OnPlane{0, 0.0},
            fall_n::bc::select_both(fall_n::bc::OnPlane{1, 0.0}, fall_n::bc::OnPlane{2, 0.0}));
        M.prescribe(at_origin, 1, 0.0);
        M.prescribe(at_origin, 2, 0.0);
        // ... and u_y at (0, 0, z_max) against rotation about x
        auto at_z_top = fall_n::bc::select_both(
            fall_n::bc::OnPlane{0, 0.0},
            fall_n::bc::select_both(fall_n::bc::OnPlane{1, 0.0}, fall_n::bc::OnPlane{2, 0.8}));
        M.prescribe(at_z_top, 1, 0.0);
        M.setup();

        D.add_plane_faces("Load", 0, x_tip);
        M.apply_surface_traction("Load", 0.0, 0.05, -0.05);

        fall_n::LinearAnalysis solver{M};
        solver.solve();

        max_u_roller = max_abs_displacement(M);
    }

    INFO("clamped max |u| = " << max_u_clamped << ", roller max |u| = " << max_u_roller);

    // Fewer constraints give more flexibility.
    CHECK(max_u_roller > max_u_clamped);

    // Both are positive.
    CHECK(max_u_clamped > 1e-12);
    CHECK(max_u_roller > 1e-12);
}

// =============================================================================
//  Non-zero prescribed values in a linear solve
// =============================================================================

TEST_CASE("LinearAnalysis reproduces a linear field prescribed on the whole boundary")
{
    // Hex8 block x in [-0.5, 0.5], y in [-0.4, 0.4], z in [0, 1.2], graded along z;
    // 5 x 5 x 7 nodes, of which 3 x 3 x 5 are interior.
    auto [D, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                  .height = 0.8,
                                                                  .length = 1.2,
                                                                  .num_cells_x = 4,
                                                                  .num_cells_y = 4,
                                                                  .num_cells_z = 6,
                                                                  .bias_power = 1.4});

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
    BeamModel M{D, mat};

    // u(x) = a + G x. G is not symmetric, so the field adds a rigid rotation to a
    // constant strain. The field lies in the Hex8 space, so the discrete solution
    // equals it at every node, and no load other than the boundary values acts.
    const std::array<double, 3> a{1.0e-3, -0.5e-3, 0.8e-3};
    const std::array<std::array<double, 3>, 3> G{
        {{1.2e-3, -0.4e-3, 0.7e-3}, {0.3e-3, -0.9e-3, 0.5e-3}, {-0.6e-3, 0.2e-3, 1.1e-3}}};
    const auto field = [&a, &G](const auto& node) {
        std::array<double, 3> u = a;
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j)
                u[i] += G[i][j] * node.coord(j);
        }
        return u;
    };

    std::vector<std::size_t> interior;
    double u_scale = 0.0;
    for (int iz = 0; iz < grid.num_nodes_z(); ++iz) {
        for (int iy = 0; iy < grid.num_nodes_y(); ++iy) {
            for (int ix = 0; ix < grid.num_nodes_x(); ++ix) {
                const auto id = static_cast<std::size_t>(grid.node_id(ix, iy, iz));
                const auto u = field(D.node(id));
                for (const double c : u)
                    u_scale = std::max(u_scale, std::abs(c));
                const bool on_boundary =
                    ix == 0 || iy == 0 || iz == 0 || ix == grid.num_nodes_x() - 1 ||
                    iy == grid.num_nodes_y() - 1 || iz == grid.num_nodes_z() - 1;
                if (on_boundary) {
                    M.prescribe(id, u);
                } else {
                    interior.push_back(id);
                }
            }
        }
    }
    REQUIRE(interior.size() == 45);
    M.setup();

    // No other test leaves a PETSc option set, so the solver runs with its defaults.
    // The bound below needs a direct solve: an iterative solve stopped at a relative
    // residual of 1e-5 does not meet it.
    fall_n::LinearAnalysis solver{M};
    solver.solve();

    double worst = 0.0;
    std::size_t worst_node = 0;
    const PetscScalar* uh = nullptr;
    VecGetArrayRead(M.displacement(), &uh);
    for (const std::size_t id : interior) {
        const auto& node = D.node(id);
        const auto u = field(node);
        const auto dofs = node.dofs();
        for (std::size_t c = 0; c < 3; ++c) {
            const double err = std::abs(static_cast<double>(uh[dofs[c]]) - u[c]);
            if (!(err <= worst)) {
                worst = err;
                worst_node = id;
            }
        }
    }
    VecRestoreArrayRead(M.displacement(), &uh);

    INFO("largest interior error " << worst << " at node " << worst_node << ", field scale "
                                   << u_scale);
    CHECK(worst <= 1.0e-10 * u_scale);
}

// =============================================================================
//  ModelState capture
// =============================================================================

// =============================================================================
//  A failed linear solve and a repeated solve
// =============================================================================

namespace {

// Sets PETSc options for the lifetime of the object and clears them after, so
// the solvers of other test cases keep their defaults.
struct ScopedPetscOptions {
    std::vector<std::string> names;
    ScopedPetscOptions(std::initializer_list<std::pair<const char*, const char*>> options)
    {
        for (const auto& [name, value] : options) {
            PetscOptionsSetValue(nullptr, name, value);
            names.emplace_back(name);
        }
    }
    ~ScopedPetscOptions()
    {
        for (const auto& name : names)
            PetscOptionsClearValue(nullptr, name.c_str());
    }
    ScopedPetscOptions(const ScopedPetscOptions&) = delete;
    ScopedPetscOptions& operator=(const ScopedPetscOptions&) = delete;
};

double state_norm(BeamModel& M)
{
    PetscReal norm = 0.0;
    VecNorm(M.displacement(), NORM_INFINITY, &norm);
    return static_cast<double>(norm);
}

} // namespace

TEST_CASE("LinearAnalysis leaves the model untouched when the linear solve fails")
{
    auto [D, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                  .height = 0.8,
                                                                  .length = 1.2,
                                                                  .num_cells_x = 2,
                                                                  .num_cells_y = 2,
                                                                  .num_cells_z = 4});
    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
    BeamModel M{D, mat};
    M.fix(fall_n::bc::OnPlane{2, 0.0});
    M.setup();
    const auto tip = static_cast<std::size_t>(
        grid.node_id(grid.num_nodes_x() - 1, grid.num_nodes_y() - 1, grid.num_nodes_z() - 1));
    M.add_load(tip, 0.0, 0.01, -0.01);
    REQUIRE(state_norm(M) == 0.0);

    {
        // One unpreconditioned CG iteration cannot reach the default tolerance.
        const ScopedPetscOptions capped{
            {"-ksp_type", "cg"}, {"-pc_type", "none"}, {"-ksp_max_it", "1"}};
        fall_n::LinearAnalysis solver{M};
        CHECK_FALSE(solver.solve());
        CHECK(solver.converged_reason() == KSP_DIVERGED_ITS);
    }
    // The partial iterate is not committed.
    CHECK(state_norm(M) == 0.0);

    fall_n::LinearAnalysis solver{M};
    CHECK(solver.solve());
    CHECK(solver.converged_reason() > 0);
    CHECK(state_norm(M) > 0.0);
}

TEST_CASE("LinearAnalysis gives the same field when solved twice")
{
    auto [D, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                  .height = 0.8,
                                                                  .length = 1.2,
                                                                  .num_cells_x = 2,
                                                                  .num_cells_y = 2,
                                                                  .num_cells_z = 4});
    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};
    BeamModel M{D, mat};
    M.fix(fall_n::bc::OnPlane{2, 0.0});
    M.setup();
    const auto tip = static_cast<std::size_t>(
        grid.node_id(grid.num_nodes_x() - 1, grid.num_nodes_y() - 1, grid.num_nodes_z() - 1));
    M.add_load(tip, 0.0, 0.01, -0.01);

    fall_n::LinearAnalysis solver{M};
    REQUIRE(solver.solve());
    const double first = state_norm(M);
    // The second solve rebuilds K, U and F after releasing those of the first.
    REQUIRE(solver.solve());
    CHECK(state_norm(M) == doctest::Approx(first).epsilon(1e-12));
    CHECK(first > 0.0);
}

TEST_CASE("ModelState capture after a linear solve")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = x_fixed});
    M.setup();

    D.add_plane_faces("Load", 0, x_tip);
    M.apply_surface_traction("Load", 0.0, 0.05, -0.05);

    fall_n::LinearAnalysis solver{M};
    solver.solve();
    M.update_strains();

    auto state = M.snapshot();

    CHECK(!state.empty());
    CHECK(state.num_nodes() == D.num_nodes());
    CHECK(state.num_elements() == M.num_elements());
    CHECK(state.has_elements());

    // Some displacement is non-zero (the beam deflects).
    bool has_nonzero_disp = false;
    for (const auto& nd : state.nodes) {
        for (double d : nd.displacement) {
            if (std::abs(d) > 1e-12) {
                has_nonzero_disp = true;
                break;
            }
        }
        if (has_nonzero_disp)
            break;
    }
    CHECK(has_nonzero_disp);

    // Some stress is non-zero.
    bool has_stress = false;
    for (const auto& ed : state.elements) {
        for (const auto& gp : ed.points) {
            for (double s : gp.stress) {
                if (std::abs(s) > 1e-12) {
                    has_stress = true;
                    break;
                }
            }
            if (has_stress)
                break;
        }
        if (has_stress)
            break;
    }
    CHECK(has_stress);

    // Node IDs are sequential and match the domain.
    bool ids_match = true;
    for (std::size_t i = 0; i < state.nodes.size(); ++i) {
        if (state.nodes[i].node != D.nodes()[i].id()) {
            ids_match = false;
            break;
        }
    }
    CHECK(ids_match);
}

// =============================================================================
//  fix on a plane fixes all DOFs
// =============================================================================

TEST_CASE("fix on a plane clamps all DOFs")
{
    fall_n::Domain<dim> D;
    fall_n::mesh::msh::DomainBuilder b(mesh_file, D);

    fall_n::mat::ElasticMaterial3D mat_inst{E_mod, nu};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    BeamModel M{D, mat};

    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = x_fixed});
    M.setup();

    D.add_plane_faces("Load", 0, x_tip);
    M.apply_surface_traction("Load", 0.0, 0.05, -0.05);

    fall_n::LinearAnalysis solver{M};
    solver.solve();

    const double mx = max_abs_displacement(M);
    INFO("max |u| = " << mx);

    CHECK(mx > 1e-6);
    // Known value is about 6.2 for HEX8.
    CHECK(mx > 0.1);
    CHECK(mx < 10.0);
}
