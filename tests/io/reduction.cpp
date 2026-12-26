// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the structural reduction policy that reconstructs section and thickness fields of beams and shells.

#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/vtk/Reduction.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/rc/sections.hh>

namespace {

using BeamSection = fall_n::mat::
    SectionLayout<fall_n::mat::Timoshenko3D, fall_n::mat::ShearTorsion, fall_n::mat::AxialFibers>;

constexpr bool approx(double a, double b, double tol = 1.0e-10)
{
    return std::abs(a - b) <= tol;
}

struct BeamFixture {
    fall_n::Node<3> n0, n1;
    fall_n::mesh::Lagrange<3, 2> element;
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::ElasticSection3D mat_instance{{.E = 200.0,
                                                .G = 80.0,
                                                .A = 0.5,
                                                .Iy = 0.2,
                                                .Iz = 0.3,
                                                .J = 0.1,
                                                .ky = 5.0 / 6.0,
                                                .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance};

    BeamFixture()
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, 2.0, 0.0, 0.0},
          element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>{&geom, mat}; }
};

struct ShellFixture {
    fall_n::Node<3> n0, n1, n2, n3;
    fall_n::mesh::Lagrange<3, 2, 2> element;
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::ElasticShellSection mat_instance{{.E = 100.0, .nu = 0.25, .t = 0.2}};
    fall_n::Material<fall_n::mat::Shell3D> mat{mat_instance};

    ShellFixture()
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, 1.0, 0.0, 0.0},
          n2{2, 0.0, 1.0, 0.0},
          n3{3, 1.0, 1.0, 0.0},
          element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_shell() { return fall_n::elem::MITC4<>{&geom, mat}; }
};

} // namespace

TEST_CASE("beam reconstruction matches section theory")
{
    BeamFixture fixture;
    auto beam = fixture.make_beam();

    Eigen::Vector<double, 12> u = Eigen::Vector<double, 12>::Zero();
    u[6] = 0.02;  // ux at node 2 -> axial strain = 0.01
    u[10] = 0.04; // theta_y at node 2 -> curvature_y = 0.02

    using BeamReduction =
        fall_n::io::vtk::Reduction<fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>>;
    const auto site = BeamReduction::sample(beam, u, 0);
    const auto field = BeamReduction::section_point(beam, u, site, 0.0, 0.5);

    CHECK(site.section.has_beam());
    CHECK(approx(site.strain[0], 0.01));
    CHECK(approx(site.strain[1], 0.02));
    CHECK(approx(field.strain_xx, 0.0));
    CHECK(approx(field.stress_xx, 0.0));
}

TEST_CASE(
    "a fiber section of one elastic material reconstructs the stresses of the closed-form section")
{
    BeamFixture fixture;
    auto exact = fixture.make_beam();

    // Four fibers of area A/4 at (±y_f, ±z_f) with y_f² = I_z/A and z_f² = I_y/A have the area
    // and the second moments of the closed-form section (A, I_y, I_z) = (0.5, 0.2, 0.3).
    const double E = 200.0, G = 80.0, A = 0.5, k = 5.0 / 6.0;
    const double y_f = std::sqrt(0.3 / A), z_f = std::sqrt(0.2 / A);
    const fall_n::mat::Prototype elastic{fall_n::mat::LinearElastic1D{E}};
    std::vector<fall_n::mat::SectionFiber<fall_n::mat::AxialFibers>> fibers;
    for (const double y : {-y_f, y_f}) {
        for (const double z : {-z_f, z_f}) {
            fibers.push_back({.place = {.y = y, .z = z, .area = 0.25 * A}, .material = elastic});
        }
    }
    const fall_n::Material<fall_n::mat::Timoshenko3D> fiber_material{
        fall_n::mat::Prototype<fall_n::mat::Timoshenko3D>{
            BeamSection{{.G = G, .ky = k, .kz = k, .J = 0.1}, fibers}}};
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3> fiber_beam{&fixture.geom, fiber_material};

    Eigen::Vector<double, 12> u = Eigen::Vector<double, 12>::Zero();
    u[6] = 0.02;  // axial strain
    u[7] = 0.03;  // shear in y
    u[8] = -0.01; // shear in z
    u[10] = 0.04; // curvature about y
    u[11] = 0.05; // curvature about z

    using BeamReduction =
        fall_n::io::vtk::Reduction<fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>>;
    const auto exact_site = BeamReduction::sample(exact, u, 0);
    const auto fiber_site = BeamReduction::sample(fiber_beam, u, 0);
    const auto a = BeamReduction::section_point(exact, u, exact_site, 0.3, -0.4);
    const auto b = BeamReduction::section_point(fiber_beam, u, fiber_site, 0.3, -0.4);

    for (int i = 0; i < 6; ++i) {
        CHECK(approx(exact_site.resultants[i], fiber_site.resultants[i]));
    }
    REQUIRE(std::abs(a.stress_xx) > 1.0e-3);
    REQUIRE(std::abs(a.stress_xy) > 1.0e-3);
    REQUIRE(std::abs(a.stress_xz) > 1.0e-3);
    CHECK(approx(a.stress_xx, b.stress_xx));
    CHECK(approx(a.stress_xy, b.stress_xy));
    CHECK(approx(a.stress_xz, b.stress_xz));
    // V = k A τ, with the shear factor and area of the snapshot
    const auto& beam = *fiber_site.section.beam;
    CHECK(approx(fiber_site.resultants[3], beam.shear_factor_y * beam.area * b.stress_xy));
    CHECK(approx(fiber_site.resultants[4], beam.shear_factor_z * beam.area * b.stress_xz));
}

TEST_CASE("a fiber section without shear stiffness reconstructs zero shear stress")
{
    BeamFixture fixture;
    const std::vector<fall_n::mat::SectionFiber<fall_n::mat::AxialFibers>> fibers{
        {.place = {.y = 0.0, .z = 0.0, .area = 0.5},
         .material = fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{200.0}}}};
    const fall_n::Material<fall_n::mat::Timoshenko3D> fiber_material{
        fall_n::mat::Prototype<fall_n::mat::Timoshenko3D>{
            BeamSection{{.G = 0.0, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 0.1}, fibers}}};
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3> beam{&fixture.geom, fiber_material};

    Eigen::Vector<double, 12> u = Eigen::Vector<double, 12>::Zero();
    u[7] = 0.03;
    using BeamReduction =
        fall_n::io::vtk::Reduction<fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>>;
    const auto site = BeamReduction::sample(beam, u, 0);
    const auto field = BeamReduction::section_point(beam, u, site, 0.1, 0.1);
    CHECK(field.stress_xy == 0.0);
    CHECK(field.stress_xz == 0.0);
}

TEST_CASE("shell through-thickness reconstruction is linear")
{
    ShellFixture fixture;
    auto shell = fixture.make_shell();

    Eigen::Vector<double, 24> u = Eigen::Vector<double, 24>::Zero();

    // Membrane epsilon_11 = 0.01 on the unit square.
    u[6] = 0.01;
    u[18] = 0.01;

    // Curvature kappa_11 = d(theta_2)/dx = 0.1
    u[10] = 0.1;
    u[22] = 0.1;

    using ShellReduction = fall_n::io::vtk::Reduction<fall_n::elem::MITC4<>>;
    const auto top = ShellReduction::thickness_point(shell, u, {0.0, 0.0}, 0.5);
    const auto bottom = ShellReduction::thickness_point(shell, u, {0.0, 0.0}, -0.5);

    CHECK(approx(top.strain_xx, 0.02));
    CHECK(approx(bottom.strain_xx, 0.0));
    CHECK(top.stress_xx > bottom.stress_xx);
}
