// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for Domain vertex storage: vertices kept in insertion order until sort_vertices, the
// lookup by id, and the binding of cells and face groups to their vertices before build().

#include <array>
#include <cmath>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>

TEST_CASE("domain stores vertices canonically")
{
    fall_n::Domain<3> domain;
    domain.add_node(2, 2.0, 0.0, 0.0);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);

    REQUIRE(domain.num_nodes() == 3);

    const auto vertices = domain.vertices();
    CHECK(vertices[0].id() == 2);
    CHECK(vertices[1].id() == 0);
    CHECK(vertices[2].id() == 1);
    CHECK(vertices[0].coord(0) == 2.0);
    CHECK(vertices[1].coord(0) == 0.0);
    CHECK(vertices[2].coord(0) == 1.0);
}

TEST_CASE("sorting the vertices keeps their ids")
{
    fall_n::Domain<3> domain;
    domain.add_node(2, 2.0, 0.0, 0.0);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);

    domain.sort_vertices();

    const auto vertices = domain.vertices();
    CHECK(vertices[0].id() == 0);
    CHECK(vertices[1].id() == 1);
    CHECK(vertices[2].id() == 2);
    for (std::size_t id = 0; id < 3; ++id) {
        CHECK(domain.vertex(id).id() == id);
        CHECK(domain.vertex(id).coord(0) == static_cast<double>(id));
    }
}

TEST_CASE("a vertex added after a lookup is found, and a missing id is reported")
{
    fall_n::Domain<3> domain;
    domain.add_node(4, 0.0, 0.0, 0.0);
    CHECK(domain.has_vertex(4));
    CHECK_FALSE(domain.has_vertex(9));
    CHECK_THROWS_KIND(domain.vertex(9), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(domain.vertex_plex_id(9), fall_n::ErrorKind::usage);

    domain.add_node(9, 1.0, 2.0, 3.0);
    CHECK(domain.has_vertex(9));
    CHECK(domain.vertex(9).coord(1) == 2.0);
    CHECK(domain.vertex(4).id() == 4);
}

TEST_CASE("the binding of the cells does not build the domain")
{
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0);
    domain.add_node(2, 0.0, 1.0);
    domain.add_node(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0, node_ids);

    CHECK(!domain.is_built());
    domain.bind_points();
    CHECK(!domain.is_built());
}

TEST_CASE("a cell has its geometry before the domain is built")
{
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0);
    domain.add_node(2, 0.0, 1.0);
    domain.add_node(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0, node_ids);

    domain.bind_points();

    const auto& element = domain.cell(0);
    const std::array<double, 2> center{0.0, 0.0};
    const auto mapped_center = element.position(center);

    CHECK(std::abs(mapped_center[0] - 0.5) < 1.0e-12);
    CHECK(std::abs(mapped_center[1] - 0.5) < 1.0e-12);
    CHECK(std::abs(element.node_point(0).coord(0) - 0.0) < 1.0e-12);
    CHECK(std::abs(element.node_point(3).coord(1) - 1.0) < 1.0e-12);

    const double area = element.integrate([](std::span<const double>) { return 1.0; });
    CHECK(std::abs(area - 1.0) < 1.0e-12);
}

TEST_CASE("boundary from a plane uses the vertex binding")
{
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0);
    domain.add_node(2, 0.0, 1.0);
    domain.add_node(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0, node_ids);

    domain.bind_points();
    CHECK(!domain.is_built());
    domain.add_plane_faces("left", 0, 0.0);
    CHECK(!domain.is_built());

    CHECK(domain.has_faces("left"));
    const auto edges = domain.faces("left");
    REQUIRE(edges.size() == 1);

    const auto& edge = edges[0];
    const std::array<double, 1> midpoint_ref{0.0};
    const auto midpoint = edge.position(midpoint_ref);
    const double length = edge.integrate([](std::span<const double>) { return 1.0; });

    CHECK(edge.num_nodes() == 2);
    CHECK(std::abs(midpoint[0] - 0.0) < 1.0e-12);
    CHECK(std::abs(midpoint[1] - 0.5) < 1.0e-12);
    CHECK(std::abs(length - 1.0) < 1.0e-12);
}

TEST_CASE("boundary from a plane needs no binding of the cells")
{
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0);
    domain.add_node(2, 0.0, 1.0);
    domain.add_node(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0, node_ids);

    // No binding before: the faces find their vertices on their own.
    domain.add_plane_faces("bottom", 1, 0.0);

    const auto edges = domain.faces("bottom");
    REQUIRE(edges.size() == 1);
    const auto& edge = edges[0];
    const std::array<double, 1> midpoint_ref{0.0};
    const auto midpoint = edge.position(midpoint_ref);
    CHECK(std::abs(midpoint[0] - 0.5) < 1.0e-12);
    CHECK(std::abs(midpoint[1] - 0.0) < 1.0e-12);
}
