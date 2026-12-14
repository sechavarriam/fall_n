// Tests for Domain vertex storage: canonical vertex order, the node view over it, and
// geometry binding of elements and boundaries without materializing analysis nodes.

#include <array>
#include <cmath>

#include "doctest.h"

#include "src/domain/Domain.hh"

TEST_CASE("domain stores vertices canonically") {
    Domain<3> domain;
    domain.add_node(2, 2.0, 0.0, 0.0);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);

    REQUIRE(domain.num_vertices() == 3);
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

TEST_CASE("sorting vertices updates the node view") {
    Domain<3> domain;
    domain.add_node(2, 2.0, 0.0, 0.0);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);

    domain.sort_vertices_by_id();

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

TEST_CASE("analysis nodes remain distinct from vertices") {
    Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);

    auto nodes = domain.nodes();
    nodes[1].set_num_dof(6);
    nodes[1].set_dof_index(0, 42);

    CHECK(domain.node(1).num_dof() == 6);
    CHECK(domain.node(1).dof_index()[0] == 42);

    const auto& vertex = domain.vertex(1);
    CHECK(vertex.id() == 1);
    CHECK(vertex.coord(0) == 1.0);
    CHECK(vertex.coord(1) == 0.0);
    CHECK(vertex.coord(2) == 0.0);
}

TEST_CASE("adding an analysis node preserves its geometry") {
    Domain<3> domain;
    Node<3> analysis_node(7, 3.5, -1.0, 2.0);
    domain.add_node(std::move(analysis_node));

    CHECK(domain.num_vertices() == 1);
    CHECK(domain.vertex(7).coord(0) == 3.5);
    CHECK(domain.vertex(7).coord(1) == -1.0);
    CHECK(domain.vertex(7).coord(2) == 2.0);

    CHECK(domain.node(7).id() == 7);
    CHECK(domain.node(7).coord(0) == 3.5);
}

TEST_CASE("geometry link does not materialize analysis nodes") {
    Domain<2> domain;
    domain.add_vertex(0, 0.0, 0.0);
    domain.add_vertex(1, 1.0, 0.0);
    domain.add_vertex(2, 0.0, 1.0);
    domain.add_vertex(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.make_element<LagrangeElement<2, 2, 2>>(
        fall_n::gauss::GaussLegendreCellIntegrator<2, 2>{}, 0, node_ids);

    CHECK(!domain.has_materialized_nodes());
    domain.link_geometry_to_elements();
    CHECK(!domain.has_materialized_nodes());
}

TEST_CASE("element geometry binds vertices before nodes") {
    Domain<2> domain;
    domain.add_vertex(0, 0.0, 0.0);
    domain.add_vertex(1, 1.0, 0.0);
    domain.add_vertex(2, 0.0, 1.0);
    domain.add_vertex(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.make_element<LagrangeElement<2, 2, 2>>(
        fall_n::gauss::GaussLegendreCellIntegrator<2, 2>{}, 0, node_ids);

    domain.link_geometry_to_elements();

    const auto& element = domain.element(0);
    const std::array<double, 2> center{0.0, 0.0};
    const auto mapped_center = element.map_local_point(center);

    CHECK(std::abs(mapped_center[0] - 0.5) < 1.0e-12);
    CHECK(std::abs(mapped_center[1] - 0.5) < 1.0e-12);
    CHECK(std::abs(element.point_p(0).coord(0) - 0.0) < 1.0e-12);
    CHECK(std::abs(element.point_p(3).coord(1) - 1.0) < 1.0e-12);

    const double area = element.integrate([](std::span<const double>) {
        return 1.0;
    });
    CHECK(std::abs(area - 1.0) < 1.0e-12);
}

TEST_CASE("boundary from a plane uses the vertex binding") {
    Domain<2> domain;
    domain.add_vertex(0, 0.0, 0.0);
    domain.add_vertex(1, 1.0, 0.0);
    domain.add_vertex(2, 0.0, 1.0);
    domain.add_vertex(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.make_element<LagrangeElement<2, 2, 2>>(
        fall_n::gauss::GaussLegendreCellIntegrator<2, 2>{}, 0, node_ids);

    domain.link_geometry_to_elements();
    CHECK(!domain.has_materialized_nodes());
    domain.create_boundary_from_plane("left", 0, 0.0);
    CHECK(!domain.has_materialized_nodes());

    CHECK(domain.has_boundary_group("left"));
    const auto edges = domain.boundary_elements("left");
    REQUIRE(edges.size() == 1);

    const auto& edge = edges[0];
    const std::array<double, 1> midpoint_ref{0.0};
    const auto midpoint = edge.map_local_point(midpoint_ref);
    const double length = edge.integrate([](std::span<const double>) {
        return 1.0;
    });

    CHECK(edge.num_nodes() == 2);
    CHECK(std::abs(midpoint[0] - 0.0) < 1.0e-12);
    CHECK(std::abs(midpoint[1] - 0.5) < 1.0e-12);
    CHECK(std::abs(length - 1.0) < 1.0e-12);
}

TEST_CASE("boundary from a plane builds the vertex index it reads") {
    Domain<2> domain;
    domain.add_vertex(0, 0.0, 0.0);
    domain.add_vertex(1, 1.0, 0.0);
    domain.add_vertex(2, 0.0, 1.0);
    domain.add_vertex(3, 1.0, 1.0);

    PetscInt node_ids[] = {0, 1, 2, 3};
    domain.make_element<LagrangeElement<2, 2, 2>>(
        fall_n::gauss::GaussLegendreCellIntegrator<2, 2>{}, 0, node_ids);

    // No geometry link before: the boundary is the first reader of the index.
    domain.create_boundary_from_plane("bottom", 1, 0.0);

    const auto edges = domain.boundary_elements("bottom");
    REQUIRE(edges.size() == 1);
    const auto& edge = edges[0];
    const std::array<double, 1> midpoint_ref{0.0};
    const auto midpoint = edge.map_local_point(midpoint_ref);
    CHECK(std::abs(midpoint[0] - 0.5) < 1.0e-12);
    CHECK(std::abs(midpoint[1] - 0.0) < 1.0e-12);
}
