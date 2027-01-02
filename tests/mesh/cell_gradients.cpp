// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests mesh::Cell::gradients: the gradients and the volume of a point have the bits of
// kin::material_gradients and of weight · measure_density, for every family of the library and for a
// cell type of the program. Tests the node ordering of Domain::add_cell.

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Dense>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/gauss/ConicalProduct.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/mesh/Spectral.hh>

namespace {

using fall_n::ErrorKind;
namespace gauss = fall_n::gauss;
namespace geom = fall_n::geom;
namespace mesh = fall_n::mesh;

// Position of reference point xi under a map with shear and a quadratic term, so that the Jacobian
// is full and changes from point to point.
template <std::size_t dim>
std::array<double, dim> bent(const geom::Point<dim>& xi)
{
    std::array<double, dim> x{};
    for (std::size_t i = 0; i < dim; ++i) {
        const double next = xi.coord((i + 1) % dim);
        x[i] = 10.0 * (static_cast<double>(i) + 1.3) *
               (xi.coord(i) + 0.21 * next + 0.07 * xi.coord(i) * next);
    }
    return x;
}

// Hexahedron of the program: it offers the operations of a bound cell and neither a reference
// cell nor a table of basis functions.
struct PlainHex {
    static constexpr std::size_t dim = 3;
    static constexpr std::size_t tdim = 3;
    static constexpr std::size_t num_nodes = 8;
    using Natural = std::array<double, 3>;

    mesh::Lagrange<3, 2, 2, 2> hex{};

    std::size_t id() const { return hex.id(); }
    PetscInt node_id(std::size_t i) const { return hex.node_id(i); }
    const geom::Point<3>& node_point(std::size_t i) const { return hex.node_point(i); }
    void bind_point(std::size_t i, const geom::Point<3>* point) { hex.bind_point(i, point); }
    std::array<double, 3> position(const Natural& xi) const { return hex.position(xi); }
    Eigen::Matrix3d jacobian(const Natural& xi) const { return hex.jacobian(xi); }
    double shape(std::size_t i, const Natural& xi) const { return hex.shape(i, xi); }
    double shape_derivative(std::size_t i, std::size_t j, const Natural& xi) const
    {
        return hex.shape_derivative(i, j, xi);
    }
};
static_assert(!mesh::BasisMapped<PlainHex>);

// Compares gradients with the evaluation at the natural point, bit by bit, at every point of the
// rule. The matrix of the caller starts with another size.
template <class Element, class Rule>
void check_bits(Element element, const std::vector<geom::Vertex<Element::dim>>& nodes)
{
    constexpr std::size_t dim = Element::dim;
    for (std::size_t a = 0; a < Element::num_nodes; ++a)
        element.bind_point(a, &nodes[a]);
    mesh::Cell<dim> cell{element, Rule{}};

    typename mesh::Cell<dim>::gradient_type dN_dX(1, static_cast<Eigen::Index>(dim));
    double volume = 0.0;
    for (std::size_t g = 0; g < cell.num_points(); ++g) {
        CAPTURE(g);
        std::array<double, dim> xi{};
        for (std::size_t k = 0; k < dim; ++k)
            xi[k] = cell.xi(g)[k];

        const double dV = cell.gradients(g, dN_dX);
        REQUIRE(static_cast<std::size_t>(dN_dX.rows()) == Element::num_nodes);
        CHECK(dN_dX == fall_n::kin::material_gradients<dim>(&cell, Element::num_nodes, xi));
        CHECK(dV == cell.weight(g) * cell.measure_density(cell.xi(g)));
        volume += dV;
    }
    CHECK(volume > 0.0);
}

// The element with its nodes at the images of its reference nodes.
template <class Element, class Rule>
void check_family()
{
    std::vector<geom::Vertex<Element::dim>> nodes;
    for (std::size_t a = 0; a < Element::num_nodes; ++a)
        nodes.emplace_back(a, bent(Element::cell_type::reference_nodes[a]));
    check_bits<Element, Rule>(Element{}, nodes);
}

} // namespace

TEST_CASE("gradients of a tensor cell")
{
    check_family<mesh::Lagrange<1, 3>, gauss::Legendre<3>>();
    check_family<mesh::Lagrange<2, 2, 2>, gauss::Legendre<2, 2>>();
    check_family<mesh::Lagrange<2, 3, 4>, gauss::Legendre<3, 4>>();
    check_family<mesh::Lagrange<3, 2, 2, 2>, gauss::Legendre<2, 2, 2>>();
    check_family<mesh::Lagrange<3, 3, 3, 3>, gauss::Legendre<3, 3, 3>>();
    check_family<mesh::Lagrange<3, 2, 3, 4>, gauss::Legendre<2, 3, 4>>();
}

TEST_CASE("gradients of a serendipity cell")
{
    check_family<mesh::Serendipity<2, 2, 2>, gauss::Legendre<3, 3>>();
    check_family<mesh::Serendipity<3, 3, 2>, gauss::Legendre<3, 3, 3>>();
}

TEST_CASE("gradients of a simplex")
{
    check_family<mesh::Simplex<2, 2, 1>, gauss::SimplexRule<2, 1>>();
    check_family<mesh::Simplex<2, 2, 2>, gauss::SimplexRule<2, 2>>();
    check_family<mesh::Simplex<3, 3, 1>, gauss::SimplexRule<3, 1>>();
    check_family<mesh::Simplex<3, 3, 2>, gauss::ConicalProduct<3, 3>>();
}

TEST_CASE("gradients of a spectral cell")
{
    check_family<mesh::Spectral<1, 6>, gauss::Lobatto<6>>();
    check_family<mesh::Spectral<2, 4, 3>, gauss::Lobatto<4, 3>>();
    check_family<mesh::Spectral<3, 4, 4, 4>, gauss::Lobatto<4, 4, 4>>();
}

TEST_CASE("a cell added with a node ordering keeps its nodes in the reference order")
{
    using Hex = mesh::Lagrange<3, 2, 2, 2>;
    // The order of a hexahedron in Gmsh and in VTK.
    std::array<PetscInt, 8> order{0, 1, 3, 2, 4, 5, 7, 6};
    std::array<PetscInt, 8> ids{10, 11, 12, 13, 14, 15, 16, 17};

    fall_n::Domain<3> domain;
    domain.reserve_nodes(8);
    for (std::size_t i = 0; i < 8; ++i) {
        const auto x = bent(Hex::cell_type::reference_nodes[static_cast<std::size_t>(order[i])]);
        domain.add_node(static_cast<std::size_t>(ids[i]), x[0], x[1], x[2]);
    }
    domain.add_cell<Hex>(gauss::Legendre<2, 2, 2>{}, 0, ids.data(), order.data());
    domain.build();

    const auto& cell = domain.cell(0);
    for (std::size_t i = 0; i < 8; ++i)
        CHECK(cell.node_id(static_cast<std::size_t>(order[i])) == ids[i]);

    // The position is the interpolation of the nodes with the shape functions, and the Jacobian is
    // its derivative.
    const std::array<double, 3> xi{0.3, -0.2, 0.45};
    const auto x = cell.position(xi);
    const auto J = cell.jacobian(xi);
    constexpr double h = 1.0e-3;
    for (std::size_t j = 0; j < 3; ++j) {
        double interpolated = 0.0;
        for (std::size_t a = 0; a < 8; ++a)
            interpolated += cell.shape(a, xi) * cell.node_point(a).coord(j);
        CHECK(x[j] == doctest::Approx(interpolated));

        auto ahead = xi;
        auto behind = xi;
        ahead[j] += h;
        behind[j] -= h;
        const auto x_ahead = cell.position(ahead);
        const auto x_behind = cell.position(behind);
        for (std::size_t i = 0; i < 3; ++i) {
            const double slope = (x_ahead[i] - x_behind[i]) / (2.0 * h);
            CHECK(J(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) ==
                  doctest::Approx(slope).epsilon(1.0e-8));
        }
    }
}

TEST_CASE("a node ordering that is not a permutation is an error of use")
{
    using Hex = mesh::Lagrange<3, 2, 2, 2>;
    std::array<PetscInt, 8> ids{0, 1, 2, 3, 4, 5, 6, 7};
    fall_n::Domain<3> domain;
    const char* text =
        "fall_n::Domain::add_cell: the node ordering of cell 3 is not a permutation of 0 to 7";

    std::array<PetscInt, 8> repeated{0, 1, 3, 3, 4, 5, 7, 6};
    CHECK_THROWS_WITH_KIND(
        domain.add_cell<Hex>(gauss::Legendre<2, 2, 2>{}, 3, ids.data(), repeated.data()), text,
        ErrorKind::usage);
    std::array<PetscInt, 8> beyond{0, 1, 3, 2, 4, 5, 7, 8};
    CHECK_THROWS_WITH_KIND(
        domain.add_cell<Hex>(gauss::Legendre<2, 2, 2>{}, 3, ids.data(), beyond.data()), text,
        ErrorKind::usage);
    std::array<PetscInt, 8> negative{0, 1, 3, 2, 4, 5, 7, -1};
    CHECK_THROWS_WITH_KIND(
        domain.add_cell<Hex>(gauss::Legendre<2, 2, 2>{}, 3, ids.data(), negative.data()), text,
        ErrorKind::usage);
}

TEST_CASE("a cell type without a reference basis evaluates its own derivatives")
{
    std::vector<geom::Vertex<3>> nodes;
    for (std::size_t a = 0; a < 8; ++a)
        nodes.emplace_back(a, bent(mesh::Lagrange<3, 2, 2, 2>::cell_type::reference_nodes[a]));
    check_bits<PlainHex, gauss::Legendre<2, 2, 2>>(PlainHex{}, nodes);
}

TEST_CASE("a surface in space has no gradients of full rank")
{
    const std::array<geom::Vertex<3>, 4> nodes{
        geom::Vertex<3>{0, 0.0, 0.0, 0.0}, geom::Vertex<3>{1, 1.0, 0.0, 0.0},
        geom::Vertex<3>{2, 0.0, 1.0, 0.0}, geom::Vertex<3>{3, 1.0, 1.0, 0.0}};
    mesh::Lagrange<3, 2, 2> face{};
    for (std::size_t a = 0; a < 4; ++a)
        face.bind_point(a, &nodes[a]);
    const mesh::Cell<3> cell{face, gauss::Legendre<2, 2>{}};
    mesh::Cell<3>::gradient_type dN_dX;
    CHECK_THROWS_KIND(cell.gradients(0, dN_dX), ErrorKind::usage);
}
