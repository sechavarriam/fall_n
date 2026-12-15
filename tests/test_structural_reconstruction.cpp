// Tests the structural reduction policy that reconstructs section and thickness fields of beams and shells.

#include <cmath>

#include "doctest.h"

#include "header_files.hh"

namespace {

constexpr bool approx(double a, double b, double tol = 1.0e-10) {
    return std::abs(a - b) <= tol;
}

struct BeamFixture {
    fall_n::Node<3> n0, n1;
    fall_n::mesh::Lagrange<3, 2> element;
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::TimoshenkoBeamMaterial3D mat_instance{200.0, 80.0, 0.5, 0.2, 0.3, 0.1, 5.0 / 6.0, 5.0 / 6.0};
    fall_n::Material<fall_n::mat::TimoshenkoBeam3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    BeamFixture()
        : n0{0, 0.0, 0.0, 0.0}
        , n1{1, 2.0, 0.0, 0.0}
        , element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}}
        , geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() {
        return BeamElement<fall_n::mat::TimoshenkoBeam3D, 3>{&geom, mat};
    }
};

struct ShellFixture {
    fall_n::Node<3> n0, n1, n2, n3;
    fall_n::mesh::Lagrange<3, 2, 2> element;
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::MindlinShellMaterial mat_instance{100.0, 0.25, 0.2};
    fall_n::Material<fall_n::mat::MindlinReissnerShell3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    ShellFixture()
        : n0{0, 0.0, 0.0, 0.0}
        , n1{1, 1.0, 0.0, 0.0}
        , n2{2, 0.0, 1.0, 0.0}
        , n3{3, 1.0, 1.0, 0.0}
        , element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}}
        , geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_shell() {
        return ShellElement<fall_n::mat::MindlinReissnerShell3D>{&geom, mat};
    }
};

} // namespace

TEST_CASE("beam reconstruction matches section theory") {
    BeamFixture fixture;
    auto beam = fixture.make_beam();

    Eigen::Vector<double, 12> u = Eigen::Vector<double, 12>::Zero();
    u[6] = 0.02;   // ux at node 2 -> axial strain = 0.01
    u[10] = 0.04;  // theta_y at node 2 -> curvature_y = 0.02

    using Policy =
        fall_n::reconstruction::StructuralReductionPolicy<BeamElement<fall_n::mat::TimoshenkoBeam3D, 3>>;
    const auto site = Policy::material_site(beam, u, 0);
    const auto field = Policy::reconstruct_section_point(beam, u, site, 0.0, 0.5);

    CHECK(site.section_snapshot.has_beam());
    CHECK(approx(site.generalized_strain[0], 0.01));
    CHECK(approx(site.generalized_strain[1], 0.02));
    CHECK(approx(field.strain_xx, 0.0));
    CHECK(approx(field.stress_xx, 0.0));
}

TEST_CASE("shell through-thickness reconstruction is linear") {
    ShellFixture fixture;
    auto shell = fixture.make_shell();

    Eigen::Vector<double, 24> u = Eigen::Vector<double, 24>::Zero();

    // Membrane epsilon_11 = 0.01 on the unit square.
    u[6] = 0.01;
    u[18] = 0.01;

    // Curvature kappa_11 = d(theta_2)/dx = 0.1
    u[10] = 0.1;
    u[22] = 0.1;

    using Policy =
        fall_n::reconstruction::StructuralReductionPolicy<ShellElement<fall_n::mat::MindlinReissnerShell3D>>;
    const auto top = Policy::reconstruct_thickness_point(shell, u, {0.0, 0.0}, 0.5);
    const auto bottom = Policy::reconstruct_thickness_point(shell, u, {0.0, 0.0}, -0.5);

    CHECK(approx(top.strain_xx, 0.02));
    CHECK(approx(bottom.strain_xx, 0.0));
    CHECK(top.stress_xx > bottom.stress_xx);
}
