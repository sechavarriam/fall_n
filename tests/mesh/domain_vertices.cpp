// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for Domain vertex storage: vertices kept in insertion order until sort_vertices, the
// node view over them, and geometry binding of elements and boundaries without materializing
// analysis nodes.

#include <array>
#include <cmath>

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

    const auto nodes = domain.nodes();
    CHECK(nodes[0].id() == 2);
    CHECK(nodes[1].id() == 0);
    CHECK(nodes[2].id() == 1);
    CHECK(nodes[0].coord(0) == 2.0);
    CHECK(nodes[1].coord(0) == 0.0);
    CHECK(nodes[2].coord(0) == 1.0);
}

TEST_CASE("sorting vertices updates the node view")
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

    const auto nodes = domain.nodes();
    CHECK(nodes[0].id() == 0);
    CHECK(nodes[1].id() == 1);
    CHECK(nodes[2].id() == 2);
    CHECK(nodes[0].coord(0) == 0.0);
    CHECK(nodes[1].coord(0) == 1.0);
    CHECK(nodes[2].coord(0) == 2.0);
}

TEST_CASE("analysis nodes remain distinct from vertices")
{
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);

    auto nodes = domain.nodes();
    nodes[1].set_num_dof(6);
    nodes[1].set_dof_index(0, 42);

    CHECK(domain.node(1).num_dofs() == 6);
    CHECK(domain.node(1).dofs()[0] == 42);

    const auto& vertex = domain.vertex(1);
    CHECK(vertex.id() == 1);
    CHECK(vertex.coord(0) == 1.0);
    CHECK(vertex.coord(1) == 0.0);
    CHECK(vertex.coord(2) == 0.0);
}

TEST_CASE("geometry link does not materialize analysis nodes")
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

TEST_CASE("element geometry binds vertices before nodes")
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

TEST_CASE("boundary from a plane builds the vertex index it reads")
{
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0);
    domain.add_node(2, 0.0, 1.0);
    domain.add_node(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0, node_ids);

    // No geometry link before: the boundary is the first reader of the index.
    domain.add_plane_faces("bottom", 1, 0.0);

    const auto edges = domain.faces("bottom");
    REQUIRE(edges.size() == 1);
    const auto& edge = edges[0];
    const std::array<double, 1> midpoint_ref{0.0};
    const auto midpoint = edge.position(midpoint_ref);
    CHECK(std::abs(midpoint[0] - 0.5) < 1.0e-12);
    CHECK(std::abs(midpoint[1] - 0.0) < 1.0e-12);
}
