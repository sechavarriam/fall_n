// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Unit tests for the beam-axis quadrature families and their use in elem::TimoshenkoBeam.

#include <cmath>

#include <Eigen/Dense>

#include "doctest.h"

// Headers of the beam elements, their cells, sections and quadrature rules.
#include <fall_n/elem/Beam.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/gauss/Family.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/gauss/Radau.hh>

// Passes when |a - b| <= tol.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

namespace {

template <typename Quadrature>
double integrate_monomial(int degree)
{
    Quadrature q;
    return q([&](std::span<const double> xi) { return std::pow(xi[0], degree); });
}

double monomial_integral(int degree)
{
    if (degree % 2 != 0) {
        return 0.0;
    }
    return 2.0 / static_cast<double>(degree + 1);
}

// Every monomial up to the advertised exactness degree integrates exactly on [-1, 1].
template <fall_n::gauss::Family family, std::size_t n>
void check_exactness_family()
{
    using Quadrature = fall_n::gauss::FamilyRule<family, n>;
    constexpr int max_degree = fall_n::gauss::FamilyTraits<family, n>::exact_degree;
    for (int degree = 0; degree <= max_degree; ++degree) {
        INFO("points: " << n << ", degree: " << degree);
        CHECK_WITHIN(integrate_monomial<Quadrature>(degree), monomial_integral(degree), 1e-11);
    }
}

template <typename Integrator>
struct BeamFixtureN3 {
    fall_n::Node<3> n0, n1, n2;
    fall_n::mesh::Lagrange<3, 3> element;
    Integrator integrator;
    fall_n::mesh::Cell<3> geom;

    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    BeamFixtureN3(double L)
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, L / 2.0, 0.0, 0.0},
          n2{2, L, 0.0, 0.0},
          element{std::array<fall_n::Node<3>*, 3>{&n0, &n1, &n2}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::TimoshenkoBeam<3>{&geom, mat}; }
};

template <typename Integrator>
struct BeamFixtureN4 {
    fall_n::Node<3> n0, n1, n2, n3;
    fall_n::mesh::Lagrange<3, 4> element;
    Integrator integrator;
    fall_n::mesh::Cell<3> geom;

    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    BeamFixtureN4(double L)
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, L / 3.0, 0.0, 0.0},
          n2{2, 2.0 * L / 3.0, 0.0, 0.0},
          n3{3, L, 0.0, 0.0},
          element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::TimoshenkoBeam<4>{&geom, mat}; }
};

} // namespace

TEST_CASE("Gauss-Legendre exactness")
{
    check_exactness_family<fall_n::gauss::Family::legendre, 1>();
    check_exactness_family<fall_n::gauss::Family::legendre, 2>();
    check_exactness_family<fall_n::gauss::Family::legendre, 3>();
    check_exactness_family<fall_n::gauss::Family::legendre, 4>();
    check_exactness_family<fall_n::gauss::Family::legendre, 5>();
}

TEST_CASE("Gauss-Lobatto exactness")
{
    check_exactness_family<fall_n::gauss::Family::lobatto, 1>();
    check_exactness_family<fall_n::gauss::Family::lobatto, 2>();
    check_exactness_family<fall_n::gauss::Family::lobatto, 3>();
    check_exactness_family<fall_n::gauss::Family::lobatto, 4>();
    check_exactness_family<fall_n::gauss::Family::lobatto, 5>();
}

TEST_CASE("Gauss-Radau left exactness")
{
    check_exactness_family<fall_n::gauss::Family::radau_left, 1>();
    check_exactness_family<fall_n::gauss::Family::radau_left, 2>();
    check_exactness_family<fall_n::gauss::Family::radau_left, 3>();
    check_exactness_family<fall_n::gauss::Family::radau_left, 4>();
    check_exactness_family<fall_n::gauss::Family::radau_left, 5>();
}

TEST_CASE("Gauss-Radau right rule mirrors the left rule")
{
    using Left = fall_n::gauss::FamilyRule<fall_n::gauss::Family::radau_left, 4>;
    using Right = fall_n::gauss::FamilyRule<fall_n::gauss::Family::radau_right, 4>;

    REQUIRE(Left::num_points == Right::num_points);

    for (std::size_t i = 0; i < Left::num_points; ++i) {
        const auto left_xi = Left::xi(i)[0];
        const auto right_xi = Right::xi(Left::num_points - 1 - i)[0];
        CHECK_WITHIN(left_xi, -right_xi, 1e-14);
        CHECK_WITHIN(Left::weight(i), Right::weight(Left::num_points - 1 - i), 1e-14);
    }
}

TEST_CASE("Lobatto Timoshenko beam shear basis tracks the station coordinates")
{
    BeamFixtureN3<fall_n::gauss::Lobatto<2>> fixture(5.0);
    auto beam = fixture.make_beam();
    const auto& basis = beam.shear_basis();

    REQUIRE(basis.num_nodes() == 2);
    CHECK_WITHIN(basis.node(0), -1.0, 1e-14);
    CHECK_WITHIN(basis.node(1), 1.0, 1e-14);

    for (std::size_t i = 0; i < basis.num_nodes(); ++i) {
        CHECK_WITHIN(basis.node(i), beam.geometry().xi(i)[0], 1e-14);
    }
}

TEST_CASE("Radau Timoshenko beam shear basis tracks the station coordinates")
{
    BeamFixtureN4<fall_n::gauss::Radau<3, fall_n::gauss::Endpoint::left>> fixture(5.0);
    auto beam = fixture.make_beam();
    const auto& basis = beam.shear_basis();

    REQUIRE(basis.num_nodes() == 3);
    CHECK_WITHIN(basis.node(0), -1.0, 1e-14);

    for (std::size_t i = 0; i < basis.num_nodes(); ++i) {
        CHECK_WITHIN(basis.node(i), beam.geometry().xi(i)[0], 1e-14);
    }
}

TEST_CASE("Lobatto Timoshenko beam stiffness is symmetric")
{
    BeamFixtureN3<fall_n::gauss::Lobatto<2>> fixture(5.0);
    auto beam = fixture.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 18 && K.cols() == 18));
    for (int i = 0; i < 18; ++i)
        for (int j = i + 1; j < 18; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}

TEST_CASE("Radau Timoshenko beam stiffness is symmetric")
{
    BeamFixtureN4<fall_n::gauss::Radau<3, fall_n::gauss::Endpoint::left>> fixture(5.0);
    auto beam = fixture.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 24 && K.cols() == 24));
    for (int i = 0; i < 24; ++i)
        for (int j = i + 1; j < 24; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}
