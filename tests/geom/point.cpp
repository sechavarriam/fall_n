// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests geom::Point<Dim>: construction, coordinate access, storage and the geom::MutablePoint
// concept; and that geom::IntegrationPoint models geom::AffinePoint, the point view.

#include <cmath>
#include <array>
#include <type_traits>

#include "doctest.h"

#include <fall_n/geom/Point.hh>
#include <fall_n/geom/IntegrationPoint.hh>

namespace {

bool approx(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) < tol;
}

} // namespace

// Compile-time checks stay as static_assert; the test cases that hold only those make no
// runtime assertions.

TEST_CASE("default construction is zero-initialized")
{
    constexpr fall_n::geom::Point<3> p{};
    static_assert(p.coord(0) == 0.0);
    static_assert(p.coord(1) == 0.0);
    static_assert(p.coord(2) == 0.0);
}

TEST_CASE("variadic constructor")
{
    constexpr fall_n::geom::Point<3> p{1.0, 2.0, 3.0};
    static_assert(p.coord(0) == 1.0);
    static_assert(p.coord(1) == 2.0);
    static_assert(p.coord(2) == 3.0);
}

TEST_CASE("array constructor")
{
    constexpr std::array<double, 2> arr{4.0, 5.0};
    constexpr fall_n::geom::Point<2> p{arr};
    static_assert(p.coord(0) == 4.0);
    static_assert(p.coord(1) == 5.0);
}

TEST_CASE("set_coord by index and by array")
{
    fall_n::geom::Point<3> p{};
    p.set_coord(0, 10.0);
    p.set_coord(1, 20.0);
    p.set_coord(2, 30.0);
    CHECK(approx(p.coord(0), 10.0));
    CHECK(approx(p.coord(1), 20.0));
    CHECK(approx(p.coord(2), 30.0));

    p.set_coord(std::array<double, 3>{7.0, 8.0, 9.0});
    CHECK(approx(p.coord(0), 7.0));
    CHECK(approx(p.coord(1), 8.0));
    CHECK(approx(p.coord(2), 9.0));
}

TEST_CASE("coord returns a reference to the internal array")
{
    fall_n::geom::Point<2> p{3.0, 4.0};
    const auto& ref = p.coord();
    CHECK(&ref == &p.coord()); // same object
    CHECK(approx(ref[0], 3.0));
    CHECK(approx(ref[1], 4.0));
}

TEST_CASE("static dim member")
{
    static_assert(fall_n::geom::Point<1>::dim == 1);
    static_assert(fall_n::geom::Point<2>::dim == 2);
    static_assert(fall_n::geom::Point<3>::dim == 3);
}

TEST_CASE("Point satisfies the MutablePoint concept")
{
    static_assert(fall_n::geom::MutablePoint<fall_n::geom::Point<1>>);
    static_assert(fall_n::geom::MutablePoint<fall_n::geom::Point<2>>);
    static_assert(fall_n::geom::MutablePoint<fall_n::geom::Point<3>>);
}

TEST_CASE("Point is usable at compile time")
{
    constexpr fall_n::geom::Point<3> p{1.0, 2.0, 3.0};
    constexpr auto arr = p.coord();
    static_assert(arr[0] == 1.0);
    static_assert(arr[1] == 2.0);
    static_assert(arr[2] == 3.0);
    // coord at runtime
    const auto& ref = p.coord();
    CHECK(approx(ref[0], 1.0));
}

TEST_CASE("one-dimensional point")
{
    constexpr fall_n::geom::Point<1> p{42.0};
    static_assert(p.coord(0) == 42.0);
    static_assert(p.dim == 1);
}

TEST_CASE("copies are independent")
{
    fall_n::geom::Point<3> a{1.0, 2.0, 3.0};
    fall_n::geom::Point<3> b = a; // copy
    b.set_coord(0, 99.0);
    CHECK(approx(a.coord(0), 1.0)); // a unchanged
    CHECK(approx(b.coord(0), 99.0));
}

TEST_CASE("variadic constructor rejects the wrong arity")
{
    // geometry::Point<3> p{1.0, 2.0};  // must not compile
    static_assert(!std::is_constructible_v<fall_n::geom::Point<3>, double, double>);
    // geometry::Point<2> q{1.0, 2.0, 3.0};  // must not compile
    static_assert(!std::is_constructible_v<fall_n::geom::Point<2>, double, double, double>);
}

TEST_CASE("coord aliases the internal storage for lvalues")
{
    fall_n::geom::Point<3> p{2.0, 4.0, 6.0};
    const auto& coords = p.coord();
    CHECK(&coords == &p.coord());
    CHECK(coords.data() == p.data());
}

TEST_CASE("data exposes contiguous coordinate storage")
{
    fall_n::geom::Point<2> p{5.0, 7.0};
    const double* data = p.data();
    CHECK(approx(data[0], 5.0));
    CHECK(approx(data[1], 7.0));

    double* mutable_data = p.data();
    mutable_data[1] = 9.0;
    CHECK(approx(p.coord(1), 9.0));
}

TEST_CASE("integration point satisfies the point view")
{
    static_assert(fall_n::geom::AffinePoint<fall_n::geom::IntegrationPoint<1>>);
    static_assert(fall_n::geom::AffinePoint<fall_n::geom::IntegrationPoint<2>>);
    static_assert(fall_n::geom::AffinePoint<fall_n::geom::IntegrationPoint<3>>);

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{1.0, 2.0, 3.0});
    gp.set_reference_weight(0.5);

    CHECK(gp.coord()[0] == 1.0);
    CHECK(gp.data() == gp.coord().data());
    CHECK(approx(gp.reference_weight(), 0.5));
}
