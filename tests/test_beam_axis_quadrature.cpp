// Unit tests for the beam-axis quadrature families and their use in TimoshenkoBeamN.

#include <cmath>

#include <Eigen/Dense>

#include "doctest.h"

// Narrow validation umbrella for the beam slice.
#include "src/validation/BeamValidationSupport.hh"

// Passes when |a - b| <= tol.
#define CHECK_WITHIN(a, b, tol)                                                   \
    do {                                                                          \
        const double within_a_ = (a);                                             \
        const double within_b_ = (b);                                             \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol)); \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                          \
    } while (false)

namespace {

template <typename Quadrature>
double integrate_monomial(int degree) {
    Quadrature q;
    return q([&](std::span<const double> xi) {
        return std::pow(xi[0], degree);
    });
}

double exact_line_monomial_integral(int degree) {
    if (degree % 2 != 0) {
        return 0.0;
    }
    return 2.0 / static_cast<double>(degree + 1);
}

// Every monomial up to the advertised exactness degree integrates exactly on [-1, 1].
template <fall_n::gauss::BeamAxisQuadratureFamily Family, std::size_t n>
void check_exactness_family() {
    using Quadrature = fall_n::gauss::BeamAxisQuadratureT<Family, n>;
    constexpr int max_degree = fall_n::gauss::BeamAxisQuadratureTraits<Family, n>::polynomial_exactness_degree;
    for (int degree = 0; degree <= max_degree; ++degree) {
        INFO("points: " << n << ", degree: " << degree);
        CHECK_WITHIN(integrate_monomial<Quadrature>(degree),
                     exact_line_monomial_integral(degree), 1e-11);
    }
}

template <typename Integrator>
struct BeamFixtureN3 {
    Node<3> n0, n1, n2;
    LagrangeElement3D<3> element;
    Integrator integrator;
    ElementGeometry<3> geom;

    TimoshenkoBeamMaterial3D mat_instance{200.0, 80.0, 0.01, 8.33e-6, 8.33e-6, 1.41e-5, 5.0/6.0, 5.0/6.0};
    Material<TimoshenkoBeam3D> mat{mat_instance, ElasticUpdate{}};

    BeamFixtureN3(double L)
        : n0{0, 0.0, 0.0, 0.0}
        , n1{1, L/2.0, 0.0, 0.0}
        , n2{2, L, 0.0, 0.0}
        , element{std::optional<std::array<Node<3>*, 3>>{std::array<Node<3>*, 3>{&n0, &n1, &n2}}}
        , geom{element, integrator}
    {
        geom.set_sieve_id(0);
    }

    auto make_beam() { return TimoshenkoBeamN<3>{&geom, mat}; }
};

template <typename Integrator>
struct BeamFixtureN4 {
    Node<3> n0, n1, n2, n3;
    LagrangeElement3D<4> element;
    Integrator integrator;
    ElementGeometry<3> geom;

    TimoshenkoBeamMaterial3D mat_instance{200.0, 80.0, 0.01, 8.33e-6, 8.33e-6, 1.41e-5, 5.0/6.0, 5.0/6.0};
    Material<TimoshenkoBeam3D> mat{mat_instance, ElasticUpdate{}};

    BeamFixtureN4(double L)
        : n0{0, 0.0, 0.0, 0.0}
        , n1{1, L / 3.0, 0.0, 0.0}
        , n2{2, 2.0 * L / 3.0, 0.0, 0.0}
        , n3{3, L, 0.0, 0.0}
        , element{std::optional<std::array<Node<3>*, 4>>{std::array<Node<3>*, 4>{&n0, &n1, &n2, &n3}}}
        , geom{element, integrator}
    {
        geom.set_sieve_id(0);
    }

    auto make_beam() { return TimoshenkoBeamN<4>{&geom, mat}; }
};

} // namespace

TEST_CASE("Gauss-Legendre exactness") {
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLegendre, 1>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLegendre, 2>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLegendre, 3>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLegendre, 4>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLegendre, 5>();
}

TEST_CASE("Gauss-Lobatto exactness") {
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLobatto, 1>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLobatto, 2>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLobatto, 3>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLobatto, 4>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussLobatto, 5>();
}

TEST_CASE("Gauss-Radau left exactness") {
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussRadauLeft, 1>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussRadauLeft, 2>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussRadauLeft, 3>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussRadauLeft, 4>();
    check_exactness_family<fall_n::gauss::BeamAxisQuadratureFamily::GaussRadauLeft, 5>();
}

TEST_CASE("Gauss-Radau right rule mirrors the left rule") {
    using Left = fall_n::gauss::BeamAxisQuadratureT<fall_n::gauss::BeamAxisQuadratureFamily::GaussRadauLeft, 4>;
    using Right = fall_n::gauss::BeamAxisQuadratureT<fall_n::gauss::BeamAxisQuadratureFamily::GaussRadauRight, 4>;

    REQUIRE(Left::num_integration_points == Right::num_integration_points);

    for (std::size_t i = 0; i < Left::num_integration_points; ++i) {
        const auto left_xi = Left::reference_integration_point(i)[0];
        const auto right_xi = Right::reference_integration_point(Left::num_integration_points - 1 - i)[0];
        CHECK_WITHIN(left_xi, -right_xi, 1e-14);
        CHECK_WITHIN(Left::weight(i), Right::weight(Left::num_integration_points - 1 - i), 1e-14);
    }
}

TEST_CASE("Lobatto Timoshenko beam shear basis tracks the station coordinates") {
    BeamFixtureN3<fall_n::gauss::GaussLobattoCellIntegrator<2>> fixture(5.0);
    auto beam = fixture.make_beam();
    const auto& basis = beam.shear_interpolation_basis();

    REQUIRE(basis.size() == 2);
    CHECK_WITHIN(basis.x(0), -1.0, 1e-14);
    CHECK_WITHIN(basis.x(1),  1.0, 1e-14);

    for (std::size_t i = 0; i < basis.size(); ++i) {
        CHECK_WITHIN(basis.x(i), beam.geometry().reference_integration_point(i)[0], 1e-14);
    }
}

TEST_CASE("Radau Timoshenko beam shear basis tracks the station coordinates") {
    BeamFixtureN4<fall_n::gauss::GaussRadauCellIntegrator<3, fall_n::gauss::Endpoint::Left>> fixture(5.0);
    auto beam = fixture.make_beam();
    const auto& basis = beam.shear_interpolation_basis();

    REQUIRE(basis.size() == 3);
    CHECK_WITHIN(basis.x(0), -1.0, 1e-14);

    for (std::size_t i = 0; i < basis.size(); ++i) {
        CHECK_WITHIN(basis.x(i), beam.geometry().reference_integration_point(i)[0], 1e-14);
    }
}

TEST_CASE("Lobatto Timoshenko beam stiffness is symmetric") {
    BeamFixtureN3<fall_n::gauss::GaussLobattoCellIntegrator<2>> fixture(5.0);
    auto beam = fixture.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 18 && K.cols() == 18));
    for (int i = 0; i < 18; ++i)
        for (int j = i + 1; j < 18; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}

TEST_CASE("Radau Timoshenko beam stiffness is symmetric") {
    BeamFixtureN4<fall_n::gauss::GaussRadauCellIntegrator<3, fall_n::gauss::Endpoint::Left>> fixture(5.0);
    auto beam = fixture.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 24 && K.cols() == 24));
    for (int i = 0; i < 24; ++i)
        for (int j = i + 1; j < 24; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}
