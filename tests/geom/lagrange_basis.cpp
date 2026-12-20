// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests math::LagrangeBasis1D, math::LagrangeInterpolator1D, geom::LagrangeBasis and
// geom::LagrangeInterpolator on polynomials that the bases reproduce exactly: a quadratic
// on three nodes, and on a 3 × 3 grid f(x, y) = x² y + 2 x y² + 1, whose degree in each
// variable is at most two.

#include "doctest.h"

#include <array>
#include <cstddef>

#include <fall_n/geom/LagrangeBasis.hh>

namespace {

constexpr std::array<double, 3> nodes{-1.0, 0.0, 1.0};

constexpr double q(double x)
{
    return x * x + 2.0 * x + 3.0;
}
constexpr double dq(double x)
{
    return 2.0 * x + 2.0;
}

constexpr double f(double x, double y)
{
    return x * x * y + 2.0 * x * y * y + 1.0;
}
constexpr double f_x(double x, double y)
{
    return 2.0 * x * y + 2.0 * y * y;
}
constexpr double f_y(double x, double y)
{
    return x * x + 4.0 * x * y;
}

// nodal values on the 3 × 3 grid, in flat node order (first index fastest)
constexpr std::array<double, 9> grid_values()
{
    std::array<double, 9> F{};
    for (std::size_t i = 0; i < 9; ++i) {
        const auto a = fall_n::util::unflatten<3, 3>(i);
        F[i] = f(nodes[a[0]], nodes[a[1]]);
    }
    return F;
}

constexpr std::array<double, 3> line_values{q(-1.0), q(0.0), q(1.0)};

} // namespace

TEST_CASE("LagrangeBasis1D is a partition of unity with the Kronecker property")
{
    const fall_n::math::LagrangeBasis1D<3> L{nodes};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(L[i](nodes[j]) == doctest::Approx(i == j ? 1.0 : 0.0));
    const double x = 0.37;
    CHECK(L[0](x) + L[1](x) + L[2](x) == doctest::Approx(1.0));
    CHECK(L.derivative(0)(x) + L.derivative(1)(x) + L.derivative(2)(x) ==
          doctest::Approx(0.0).epsilon(1e-14));
}

TEST_CASE("LagrangeInterpolator1D reproduces a quadratic and its derivative")
{
    const fall_n::math::LagrangeInterpolator1D<3> p{nodes, line_values};
    for (double x : {-0.8, -0.25, 0.3, 0.9}) {
        CHECK(p(x) == doctest::Approx(q(x)));
        CHECK(p.derivative(x) == doctest::Approx(dq(x)));
    }
}

TEST_CASE("geom::LagrangeBasis on one axis interpolates and differentiates")
{
    constexpr fall_n::geom::LagrangeBasis<3> basis{nodes};
    for (double x : {-0.8, 0.3}) {
        const std::array<double, 1> X{x};
        CHECK(basis.interpolate(line_values, X) == doctest::Approx(q(x)));
        CHECK(basis.interpolate_derivative(line_values, X, 0) == doctest::Approx(dq(x)));
    }
}

TEST_CASE("geom::LagrangeBasis on a 3 x 3 grid reproduces f and its gradient")
{
    constexpr fall_n::geom::LagrangeBasis<3, 3> basis{nodes, nodes};
    constexpr auto F = grid_values();
    for (auto [x, y] : {std::array{0.3, -0.4}, std::array{-0.7, 0.55}, std::array{1.0, 1.0}}) {
        const std::array<double, 2> X{x, y};
        CHECK(basis.interpolate(F, X) == doctest::Approx(f(x, y)));
        CHECK(basis.interpolate_derivative(F, X, 0) == doctest::Approx(f_x(x, y)));
        CHECK(basis.interpolate_derivative(F, X, 1) == doctest::Approx(f_y(x, y)));
    }
}

TEST_CASE("geom::LagrangeInterpolator evaluates the interpolant in one and two dimensions")
{
    static constexpr fall_n::geom::LagrangeBasis<3> line{nodes};
    constexpr fall_n::geom::LagrangeInterpolator<3> p1{line, line_values};
    CHECK(p1(std::array<double, 1>{0.3}) == doctest::Approx(q(0.3)));

    static constexpr fall_n::geom::LagrangeBasis<3, 3> grid{nodes, nodes};
    constexpr fall_n::geom::LagrangeInterpolator<3, 3> p2{grid, grid_values()};
    CHECK(p2(std::array<double, 2>{0.3, -0.4}) == doctest::Approx(f(0.3, -0.4)));
}
