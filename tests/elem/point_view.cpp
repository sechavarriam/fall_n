// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that material points and material sections forward the point view of the integration
// point they are bound to, and the tangent of their law, and that the point snapshots of a
// type-erased element place a plane point in three dimensions.

#include <array>
#include <cmath>
#include <cstddef>
#include <new>
#include <type_traits>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/geom/IntegrationPoint.hh>
#include <fall_n/elem/MaterialPoint.hh>
#include <fall_n/elem/MaterialSection.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/StressUpdate.hh>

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

TEST_CASE("material point forwards the coordinate view")
{
    using Space = fall_n::mat::Solid3D;

    fall_n::Material<Space> material{fall_n::mat::ElasticMaterial3D{200.0e9, 0.3},
                                     fall_n::mat::ElasticUpdate{}};
    fall_n::elem::MaterialPoint<Space> mp(material);

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.25, 0.5, 0.75});
    gp.set_reference_weight(2.0);
    mp.bind(gp);

    static_assert(fall_n::geom::AffinePoint<fall_n::elem::MaterialPoint<Space>>);
    CHECK(mp.integration_point() == &gp);
    CHECK(mp.data() == gp.data());
    CHECK(approx(mp.coord(1), 0.5));
    CHECK(approx(mp.weight(), 2.0));
    CHECK(approx(mp.constitutive_cref().tangent()(0, 0), material.tangent()(0, 0)));
}

TEST_CASE("a material point is unbound until bind, and both sites need a law")
{
    using Space = fall_n::mat::Solid3D;
    using Point = fall_n::elem::MaterialPoint<Space>;
    const fall_n::Material<Space> material{fall_n::mat::ElasticMaterial3D{200.0e9, 0.3},
                                           fall_n::mat::ElasticUpdate{}};

    // Storage filled with a nonzero pattern, which a member without an initializer would keep.
    alignas(Point) std::array<std::byte, sizeof(Point)> storage;
    storage.fill(std::byte{0xA5});
    auto* point = ::new (static_cast<void*>(storage.data())) Point{material};
    CHECK(point->integration_point() == nullptr);
    point->~Point();

    static_assert(!std::is_default_constructible_v<Point>);
    static_assert(
        !std::is_default_constructible_v<fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D>>);
}

TEST_CASE("material section forwards the integration point view")
{
    fall_n::mat::TimoshenkoMaterial3D mat_instance{
        {.E = 200e9, .G = 80e9, .A = 0.01, .Iy = 8.33e-6, .Iz = 8.33e-6, .J = 1.41e-5}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{mat_instance,
                                                         fall_n::mat::ElasticUpdate{}};
    fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D> ms(std::move(material));

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.75, 0.0, 0.0});
    gp.set_reference_weight(1.5);
    ms.bind(gp);

    static_assert(
        fall_n::geom::AffinePoint<fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D>>);
    CHECK(ms.integration_point() == &gp);
    CHECK(ms.data() == gp.data());
    CHECK(approx(ms.coord(0), 0.75));
    CHECK(approx(ms.weight(), 1.5));
    CHECK(ms.constitutive_cref().section_snapshot().beam.has_value());
}

TEST_CASE("material section stiffness")
{
    // Build a Timoshenko beam section constitutive site through the alias
    // mat::TimoshenkoMaterial3D.
    fall_n::mat::TimoshenkoMaterial3D mat_instance{
        {.E = 200.0e9, .G = 80.0e9, .A = 0.01, .Iy = 8.33e-6, .Iz = 8.33e-6, .J = 1.41e-5}};

    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D> ms(std::move(mat));

    // The section stiffness matrix should be 6×6
    auto C = ms.tangent();
    CHECK(C.rows() == 6);
    CHECK(C.cols() == 6);

    // Diagonal should be non-zero
    CHECK(C(0, 0) > 0); // EA
    CHECK(C(1, 1) > 0); // EI_y
}

TEST_CASE("material section binds an integration point")
{
    fall_n::mat::TimoshenkoMaterial3D mat_instance{
        {.E = 200e9, .G = 80e9, .A = 0.01, .Iy = 8.33e-6, .Iz = 8.33e-6, .J = 1.41e-5}};

    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D> ms(std::move(mat));

    fall_n::geom::IntegrationPoint<3> gp;
    std::array<double, 3> coord{0.5, 0.0, 0.0};
    gp.set_coord(coord);

    ms.bind(gp);

    auto c = ms.coord();
    CHECK_WITHIN(c[0], 0.5, 1e-15);
    CHECK(ms.data() == gp.data());
    CHECK_WITHIN(ms.weight(), 0.0, 1e-15);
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
    domain.setup_integration_points();

    using Quad = fall_n::elem::Continuum<fall_n::mat::Plane2D>;
    Quad quad{&domain.cell(0),
              fall_n::Material<fall_n::mat::Plane2D>{
                  fall_n::mat::InelasticMaterial<fall_n::mat::KoBathePlaneStress>{30.0},
                  fall_n::mat::InelasticUpdate{}}};
    // A displacement with the uniform small strain (ε_xx, ε_yy, γ_xy), within the elastic range
    // of the law: u_x = ε_xx x + γ_xy y / 2 and u_y = ε_yy y + γ_xy x / 2. The points keep no
    // strain, so the snapshots read it from the displacement.
    const Eigen::Vector3d eps{1.0e-5, -2.0e-5, 3.0e-5};
    quad.declare_dofs();
    PetscInt next = 0;
    Vec u = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, 8, &u);
    for (auto& node : domain.nodes()) {
        const std::array<PetscInt, 2> dofs{next, next + 1};
        node.set_dof_index(dofs);
        const double x = node.coord(0);
        const double y = node.coord(1);
        VecSetValue(u, next, eps[0] * x + 0.5 * eps[2] * y, INSERT_VALUES);
        VecSetValue(u, next + 1, eps[1] * y + 0.5 * eps[2] * x, INSERT_VALUES);
        next += 2;
    }
    VecAssemblyBegin(u);
    VecAssemblyEnd(u);

    const auto strain = quad.material_points(u)[0].strain();
    const auto response = quad.points().stress(0, strain);
    const Eigen::Vector3d sigma = response.components();
    REQUIRE(std::abs(sigma[2]) > 0.0);

    const fall_n::Element handle{quad};
    const auto snaps = handle.point_snapshots(u);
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
