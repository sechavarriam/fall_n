// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the views of the material points of an element forward the point view of their
// integration points and the tangent of the virgin material, and that the point snapshots of a
// type-erased element place a plane point in three dimensions.

#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>
#include <petsc.h>

#include "dofs.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/geom/IntegrationPoint.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>

// Passes when |a - b| <= tol, with both operands in the message.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

namespace {

bool approx(double a, double b, double tol = 1.0e-12)
{
    return std::abs(a - b) < tol;
}

} // namespace

TEST_CASE("the point views of an element forward the view of their integration points")
{
    using Space = fall_n::mat::Solid3D;
    fall_n::Domain<3> domain;
    for (int n = 0; n < 8; ++n) {
        domain.add_node(n, (n & 1) != 0 ? 2.0 : 0.0, (n & 2) != 0 ? 1.0 : 0.0,
                        (n & 4) != 0 ? 0.5 : 0.0);
    }
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        conn.data());
    domain.build();

    const fall_n::Material<Space> material{fall_n::mat::LinearElastic3D{200.0e9, 0.3}};
    const fall_n::elem::Continuum<Space> hexahedron{&domain.cell(0), material};
    const Eigen::VectorXd at_rest = Eigen::VectorXd::Zero(24);
    const auto views = hexahedron.material_points(at_rest);

    const auto& places = domain.cell(0).integration_points();
    REQUIRE(views.size() == places.size());
    for (std::size_t g = 0; g < views.size(); ++g) {
        CAPTURE(g);
        const auto view = views[g];
        CHECK(&view.integration_point() == &places[g]);
        CHECK(view.coord() == places[g].coord());
        CHECK(view.coord(1) == places[g].coord(1));
        CHECK(view.weight() == places[g].reference_weight());
        // The tangent without a strain is the one of the virgin material.
        CHECK(approx(view.tangent()(0, 0), hexahedron.points().initial_tangent()(0, 0)));
    }

    // A view owns nothing: a copy is the same point.
    const auto copy = views[3];
    CHECK(&copy.integration_point() == &views[3].integration_point());
}

TEST_CASE("point snapshots of a quadrilateral lie in the plane z = 0 and keep the 3D Voigt order")
{
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 2.0, 0.0);
    domain.add_node(2, 0.0, 1.0);
    domain.add_node(3, 2.0, 1.0);
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0,
                                                     conn.data());
    domain.build();

    using Quad = fall_n::elem::Continuum<fall_n::mat::Plane2D>;
    Quad quad{&domain.cell(0),
              fall_n::Material<fall_n::mat::Plane2D>{fall_n::mat::KoBathePlaneStress{30.0}}};
    // A displacement with the uniform small strain (ε_xx, ε_yy, γ_xy), within the elastic range
    // of the law: u_x = ε_xx x + γ_xy y / 2 and u_y = ε_yy y + γ_xy x / 2. The points keep no
    // strain, so the snapshots read it from the displacement.
    const Eigen::Vector3d eps{1.0e-5, -2.0e-5, 3.0e-5};
    const auto map = fall_n::test::number_dofs(fall_n::DofMap{domain}, quad);
    Vec u = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 8, &u);
    for (const auto& node : domain.vertices()) {
        const PetscInt first = map.dofs(node.id()).front();
        const double x = node.coord(0);
        const double y = node.coord(1);
        VecSetValue(u, first, eps[0] * x + 0.5 * eps[2] * y, INSERT_VALUES);
        VecSetValue(u, first + 1, eps[1] * y + 0.5 * eps[2] * x, INSERT_VALUES);
    }
    VecAssemblyBegin(u);
    VecAssemblyEnd(u);

    const auto strain = quad.material_points(fall_n::petsc::DofField{u})[0].strain();
    const auto response = quad.points().stress(0, strain);
    const Eigen::Vector3d sigma = response.components();
    REQUIRE(std::abs(sigma[2]) > 0.0);

    const fall_n::Element<2> handle{quad};
    const auto snaps = handle.point_snapshots(fall_n::petsc::DofField{u});
    REQUIRE(snaps.size() == 4);
    const auto& points = domain.cell(0).integration_points();
    for (std::size_t g = 0; g < snaps.size(); ++g) {
        CAPTURE(g);
        CHECK(snaps[g].position[0] == points[g].coord(0));
        CHECK(snaps[g].position[1] == points[g].coord(1));
        CHECK(snaps[g].position[2] == 0.0);
        // (σ_xx, σ_yy, σ_xy) go to the slots 0, 1 and 5 of [xx, yy, zz, yz, xz, xy].
        CHECK_WITHIN(snaps[g].stress[0], sigma[0], 1.0e-9 * std::abs(sigma[0]));
        CHECK_WITHIN(snaps[g].stress[1], sigma[1], 1.0e-9 * std::abs(sigma[1]));
        CHECK(snaps[g].stress[2] == 0.0);
        CHECK_WITHIN(snaps[g].stress[5], sigma[2], 1.0e-9 * std::abs(sigma[2]));
        CHECK_WITHIN(snaps[g].strain[0], eps[0], 1.0e-18);
        CHECK_WITHIN(snaps[g].strain[1], eps[1], 1.0e-18);
        CHECK(snaps[g].strain[2] == 0.0);
        CHECK_WITHIN(snaps[g].strain[5], eps[2], 1.0e-18);
    }
    VecDestroy(&u);
}
