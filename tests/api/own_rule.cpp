// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that a program brings a quadrature rule of its own to the cells of the library, with the
// code that the guide docs/guides/add-element.md shows. The rule has 14 points on the cube and is
// exact to degree 5, where a product of Gauss rules needs 27. A cube of one 20-node hexahedron
// is stretched with it and with the product rule, and both give the uniform stress state.

#include <array>
#include <cmath>
#include <cstddef>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/Rule.hh>
#include <fall_n/geom/SerendipityCell.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Serendipity.hh>

namespace {

namespace gauss = fall_n::gauss;
namespace mat = fall_n::mat;

/// The 14-point rule on [−1, 1]³: six points on the axes and eight on the diagonals.
struct FourteenPoints {
    static constexpr std::size_t num_points = 14;

    static constexpr double a = 0.79582242575422146; // √(19/30)
    static constexpr double b = 0.75878691063932815; // √(19/33)
    static constexpr std::array<std::array<double, 3>, num_points> nodes{{{-a, 0.0, 0.0},
                                                                          {a, 0.0, 0.0},
                                                                          {0.0, -a, 0.0},
                                                                          {0.0, a, 0.0},
                                                                          {0.0, 0.0, -a},
                                                                          {0.0, 0.0, a},
                                                                          {-b, -b, -b},
                                                                          {b, -b, -b},
                                                                          {-b, b, -b},
                                                                          {b, b, -b},
                                                                          {-b, -b, b},
                                                                          {b, -b, b},
                                                                          {-b, b, b},
                                                                          {b, b, b}}};

    static constexpr const std::array<double, 3>& xi(std::size_t i) { return nodes[i]; }
    static constexpr double weight(std::size_t i) { return i < 6 ? 320.0 / 361.0 : 121.0 / 361.0; }
};

static_assert(gauss::Rule<FourteenPoints>);

using Hex20 = fall_n::mesh::Serendipity<3, 3, 2>;
using Solid = fall_n::elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;

constexpr double young = 200.0;
constexpr double poisson = 0.3;
constexpr double stretch = 1.0e-3;

// What a cube of side 2 returns when its face x = 1 moves by 2 · stretch and the others are free.
struct Stretched {
    std::size_t num_points{0};
    double side{0.0}; // displacement of the free corner along y
};

template <class Rule>
[[nodiscard]] Stretched stretch_cube()
{
    const auto& corners = fall_n::geom::SerendipityCell<3, 2>::reference_nodes;
    fall_n::Domain<3> domain;
    std::array<PetscInt, Hex20::num_nodes> nodes{};
    std::size_t far_corner = 0;
    for (std::size_t n = 0; n < nodes.size(); ++n) {
        domain.add_node(n, corners[n].coord(0), corners[n].coord(1), corners[n].coord(2));
        nodes[n] = static_cast<PetscInt>(n);
        if (corners[n].coord(0) + corners[n].coord(1) + corners[n].coord(2) > 2.9) {
            far_corner = n;
        }
    }
    domain.add_cell<Hex20>(Rule{}, 0, nodes.data());
    domain.build();

    fall_n::Model<Solid> model{domain, mat::LinearElastic3D{young, poisson}};
    for (int axis = 0; axis < 3; ++axis) {
        model.prescribe(fall_n::bc::OnPlane{.axis = axis, .at = -1.0},
                        static_cast<std::size_t>(axis), 0.0);
    }
    model.prescribe(fall_n::bc::OnPlane{.axis = 0, .at = 1.0}, 0, 2.0 * stretch);
    fall_n::LinearAnalysis analysis{model};
    REQUIRE(analysis.solve());

    Stretched out;
    out.num_points = domain.cell(0).num_points();
    out.side = fall_n::io::translation(model, far_corner)[1];
    return out;
}

} // namespace

TEST_CASE("the rule of the program is exact to degree five")
{
    const auto integral = [](int p, int q, int r) {
        double sum = 0.0;
        for (std::size_t i = 0; i < FourteenPoints::num_points; ++i) {
            const auto& x = FourteenPoints::xi(i);
            sum += FourteenPoints::weight(i) * std::pow(x[0], p) * std::pow(x[1], q) *
                   std::pow(x[2], r);
        }
        return sum;
    };
    const auto exact = [](int p) { return p % 2 == 1 ? 0.0 : 2.0 / (p + 1.0); };
    for (int p = 0; p <= 5; ++p) {
        for (int q = 0; p + q <= 5; ++q) {
            for (int r = 0; p + q + r <= 5; ++r) {
                CHECK(std::abs(integral(p, q, r) - exact(p) * exact(q) * exact(r)) <= 1.0e-14);
            }
        }
    }
    CHECK(std::abs(integral(6, 0, 0) - 8.0 / 7.0) > 1.0e-2); // degree six is not exact
}

TEST_CASE("a cell takes the rule of the program and the element works on it")
{
    const auto own = stretch_cube<FourteenPoints>();
    const auto product = stretch_cube<gauss::Legendre<3, 3, 3>>();
    CHECK(own.num_points == 14);
    CHECK(product.num_points == 27);
    CHECK(own.side == doctest::Approx(-2.0 * poisson * stretch).epsilon(1.0e-10));
    CHECK(product.side == doctest::Approx(-2.0 * poisson * stretch).epsilon(1.0e-10));
}
