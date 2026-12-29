// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the lengths of <fall_n/mesh/cell_size.hh> on cells of known shape: a brick, the same
// brick turned in space, a rectangle and a tetrahedron.

#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/mesh/cell_size.hh>

namespace {

namespace geom = fall_n::geom;
namespace mesh = fall_n::mesh;

std::array<double, 3> to_array(const Eigen::Vector3d& v)
{
    return {v[0], v[1], v[2]};
}

/// A brick of sides (a, b, c) along the columns of a rotation, with its nodes.
class Brick {
public:
    Brick(double a, double b, double c, const Eigen::Matrix3d& turn = Eigen::Matrix3d::Identity())
        : nodes_{corner(0, a, b, c, turn), corner(1, a, b, c, turn), corner(2, a, b, c, turn),
                 corner(3, a, b, c, turn), corner(4, a, b, c, turn), corner(5, a, b, c, turn),
                 corner(6, a, b, c, turn), corner(7, a, b, c, turn)},
          cell_{mesh::Lagrange<3, 2, 2, 2>{std::array<const geom::Vertex<3>*, 8>{
                    &nodes_[0], &nodes_[1], &nodes_[2], &nodes_[3], &nodes_[4], &nodes_[5],
                    &nodes_[6], &nodes_[7]}},
                fall_n::gauss::Legendre<2, 2, 2>{}}
    {
    }
    Brick(const Brick&) = delete;
    Brick& operator=(const Brick&) = delete;

    [[nodiscard]] const mesh::Cell<3>& cell() const noexcept { return cell_; }

private:
    // Tensor-product order: the first index runs fastest.
    static geom::Vertex<3>
    corner(std::size_t n, double a, double b, double c, const Eigen::Matrix3d& turn)
    {
        const Eigen::Vector3d local{a * static_cast<double>(n & 1U),
                                    b * static_cast<double>((n >> 1U) & 1U),
                                    c * static_cast<double>((n >> 2U) & 1U)};
        const Eigen::Vector3d x = turn * local + Eigen::Vector3d{0.3, -1.1, 2.0};
        return geom::Vertex<3>{n, x[0], x[1], x[2]};
    }

    std::array<geom::Vertex<3>, 8> nodes_;
    mesh::Cell<3> cell_;
};

Eigen::Matrix3d turned()
{
    return (Eigen::AngleAxisd{0.7, Eigen::Vector3d{1.0, 2.0, -0.5}.normalized()} *
            Eigen::AngleAxisd{-1.3, Eigen::Vector3d::UnitY()})
        .toRotationMatrix();
}

} // namespace

TEST_CASE("the extension of a brick along its edges is the length of those edges")
{
    const Brick brick{2.0, 3.0, 5.0};
    const auto& cell = brick.cell();

    // The brick does not start at the origin, so the differences of coordinates round.
    CHECK(mesh::extent_along(cell, {1.0, 0.0, 0.0}) == doctest::Approx(2.0).epsilon(1.0e-14));
    // The direction needs no unit length, and its sense does not matter.
    CHECK(mesh::extent_along(cell, {0.0, 4.0, 0.0}) == doctest::Approx(3.0).epsilon(1.0e-14));
    CHECK(mesh::extent_along(cell, {0.0, 0.0, -0.25}) == doctest::Approx(5.0).epsilon(1.0e-14));
    // Along a diagonal of a face, the shadow of both edges.
    CHECK(mesh::extent_along(cell, {1.0, 1.0, 0.0}) ==
          doctest::Approx((2.0 + 3.0) / std::sqrt(2.0)).epsilon(1.0e-14));

    CHECK_THROWS_AS((void)mesh::extent_along(cell, {0.0, 0.0, 0.0}), fall_n::Error);
}

TEST_CASE("the largest side of a brick is its longest edge at every point")
{
    const Brick brick{2.0, 3.0, 5.0};
    for (std::size_t g = 0; g < brick.cell().num_points(); ++g) {
        CAPTURE(g);
        CHECK(mesh::largest_side(brick.cell(), g) == doctest::Approx(5.0).epsilon(1.0e-14));
    }
    CHECK(mesh::equivalent_side(brick.cell()) == doctest::Approx(std::cbrt(30.0)).epsilon(1.0e-14));
}

TEST_CASE("the sides of a brick do not depend on its orientation")
{
    const Eigen::Matrix3d turn = turned();
    const Brick brick{2.0, 3.0, 5.0, turn};
    const auto& cell = brick.cell();

    for (std::size_t g = 0; g < cell.num_points(); ++g) {
        CAPTURE(g);
        CHECK(mesh::largest_side(cell, g) == doctest::Approx(5.0).epsilon(1.0e-13));
    }
    CHECK(mesh::equivalent_side(cell) == doctest::Approx(std::cbrt(30.0)).epsilon(1.0e-13));
    CHECK(mesh::extent_along(cell, to_array(turn.col(0))) == doctest::Approx(2.0).epsilon(1.0e-13));
    CHECK(mesh::extent_along(cell, to_array(turn.col(1))) == doctest::Approx(3.0).epsilon(1.0e-13));
    CHECK(mesh::extent_along(cell, to_array(turn.col(2))) == doctest::Approx(5.0).epsilon(1.0e-13));
    // Along a global axis the turned brick casts a longer shadow than its shortest edge.
    CHECK(mesh::extent_along(cell, {1.0, 0.0, 0.0}) > 2.0);
}

TEST_CASE("a rectangle in the plane")
{
    geom::Vertex<2> n1{0, 0.0, 0.0};
    geom::Vertex<2> n2{1, 2.0, 0.0};
    geom::Vertex<2> n3{2, 0.0, 3.0};
    geom::Vertex<2> n4{3, 2.0, 3.0};
    const mesh::Cell<2> cell{
        mesh::Lagrange<2, 2, 2>{std::array<const geom::Vertex<2>*, 4>{&n1, &n2, &n3, &n4}},
        fall_n::gauss::Legendre<2, 2>{}};

    CHECK(mesh::extent_along(cell, {1.0, 0.0}) == 2.0);
    CHECK(mesh::extent_along(cell, {0.0, 1.0}) == 3.0);
    for (std::size_t g = 0; g < cell.num_points(); ++g) {
        CHECK(mesh::largest_side(cell, g) == doctest::Approx(3.0).epsilon(1.0e-14));
    }
    CHECK(mesh::equivalent_side(cell) == doctest::Approx(std::sqrt(6.0)).epsilon(1.0e-14));
}

TEST_CASE("a tetrahedron with three edges along the axes")
{
    geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    geom::Vertex<3> n1{1, 2.0, 0.0, 0.0};
    geom::Vertex<3> n2{2, 0.0, 3.0, 0.0};
    geom::Vertex<3> n3{3, 0.0, 0.0, 5.0};
    const mesh::Cell<3> cell{
        mesh::Simplex<3, 3, 1>{std::array<const geom::Vertex<3>*, 4>{&n0, &n1, &n2, &n3}},
        fall_n::gauss::SimplexRule<3, 1>{}};

    CHECK(mesh::extent_along(cell, {0.0, 1.0, 0.0}) == 3.0);
    for (std::size_t g = 0; g < cell.num_points(); ++g) {
        CHECK(mesh::largest_side(cell, g) == doctest::Approx(5.0).epsilon(1.0e-14));
    }
    // Volume 2·3·5/6.
    CHECK(mesh::equivalent_side(cell) == doctest::Approx(std::cbrt(5.0)).epsilon(1.0e-13));
}
