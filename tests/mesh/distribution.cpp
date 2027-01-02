// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The distribution of a mesh over the ranks of a communicator: the bisection of the centers of
// the cells, and what Domain::build leaves on each rank.
//
// CTest runs the program on one rank and, when mpiexec is available, on two and on three. Every
// check holds for any number of ranks: the parts add up to the mesh that all of them describe.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/mesh/partition.hh>

namespace {

namespace mesh = fall_n::mesh;

/// Rank of this process in the world.
int world_rank()
{
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    return rank;
}

/// Number of processes of the world.
int world_size()
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return size;
}

/// Sum of a value over the ranks.
template <typename T>
T sum(T value)
{
    auto number = static_cast<double>(value);
    MPI_Allreduce(MPI_IN_PLACE, &number, 1, MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
    return static_cast<T>(number);
}

/// A box of 2 × 2 × 6 hexahedra with a chain of bars and a loose node, on every rank.
template <typename Hex, typename Rule>
fall_n::Domain<3> mixed_mesh(int step)
{
    fall_n::Domain<3> domain{PETSC_COMM_WORLD};
    const std::array<int, 3> cells{2, 2, 6};
    const std::array<int, 3> nodes{2 * step + 1, 2 * step + 1, 6 * step + 1};
    const auto id = [&](int i, int j, int k) {
        return static_cast<PetscInt>(i + nodes[0] * (j + nodes[1] * k));
    };
    for (int k = 0; k < nodes[2]; ++k)
        for (int j = 0; j < nodes[1]; ++j)
            for (int i = 0; i < nodes[0]; ++i)
                domain.add_node(static_cast<std::size_t>(id(i, j, k)), 1.0 * i / step,
                                1.0 * j / step, 1.0 * k / step);

    std::size_t tag = 0;
    for (int k = 0; k < cells[2]; ++k)
        for (int j = 0; j < cells[1]; ++j)
            for (int i = 0; i < cells[0]; ++i) {
                std::vector<PetscInt> conn;
                for (int c = 0; c <= step; ++c)
                    for (int b = 0; b <= step; ++b)
                        for (int a = 0; a <= step; ++a)
                            conn.push_back(id(step * i + a, step * j + b, step * k + c));
                domain.add_cell<Hex>(Rule{}, tag++, conn.data())
                    .set_group(k < 3 ? "lower" : "upper");
            }
    for (int k = 0; k + 1 < nodes[2]; ++k) {
        std::array<PetscInt, 2> conn{id(0, 0, k), id(0, 0, k + 1)};
        domain.add_cell<mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, tag++, conn.data())
            .set_group("bars");
    }
    domain.add_node(5000, 9.0, 9.0, 9.0); // a node that no cell uses
    return domain;
}

/// The checks that hold for any mesh and any partition of it.
void check_parts(const fall_n::Domain<3>& domain,
                 std::size_t num_cells,
                 std::size_t num_nodes,
                 std::size_t num_points)
{
    CHECK(domain.is_built());
    CHECK(domain.is_distributed() == (world_size() > 1));
    CHECK(domain.num_global_cells() == num_cells);
    CHECK(domain.num_global_nodes() == num_nodes);
    CHECK(sum(domain.num_cells()) == num_cells);
    CHECK(sum(domain.num_integration_points()) == num_points);
    CHECK(domain.plex_dim() == 3);

    // Every node has one owner, and only the vertices of this rank answer.
    std::size_t owned = 0;
    for (const auto& vertex : domain.vertices()) {
        CHECK(domain.has_vertex(vertex.id()));
        CHECK(domain.is_mesh_node(vertex.id()));
        owned += domain.owns_vertex(vertex.id()) ? 1 : 0;
    }
    CHECK(sum(owned) == num_nodes);
    CHECK_FALSE(domain.is_mesh_node(4999));
    CHECK_FALSE(domain.has_vertex(4999));

    // Each cell of the mesh is on one rank, and its points keep the numbering of the mesh.
    std::vector<int> seen(num_cells, 0);
    std::vector<int> points(num_points, 0);
    for (std::size_t e = 0; e < domain.num_cells(); ++e) {
        const auto& cell = domain.cell(e);
        CHECK(cell.plex_id() == static_cast<PetscInt>(e));
        CHECK(cell.id() == domain.global_cell_index(e));
        ++seen[domain.global_cell_index(e)];
        for (const auto& point : cell.integration_points())
            ++points[point.id()];
    }
    MPI_Allreduce(MPI_IN_PLACE, seen.data(), static_cast<int>(seen.size()), MPI_INT, MPI_SUM,
                  PETSC_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, points.data(), static_cast<int>(points.size()), MPI_INT, MPI_SUM,
                  PETSC_COMM_WORLD);
    CHECK(std::ranges::all_of(seen, [](int n) { return n == 1; }));
    CHECK(std::ranges::all_of(points, [](int n) { return n == 1; }));

    // PETSc accepts the owners, and a value sent by the owner of a node is that of the node.
    CHECK(DMPlexCheckPointSF(domain.plex.dm, nullptr, PETSC_FALSE) == PETSC_SUCCESS);
    PetscSF shared = nullptr;
    REQUIRE(DMGetPointSF(domain.plex.dm, &shared) == PETSC_SUCCESS);
    std::vector<PetscInt> ids(domain.num_cells() + domain.num_nodes(), -1);
    std::vector<PetscInt> received(ids.size(), -1);
    for (const auto& vertex : domain.vertices()) {
        const auto at = static_cast<std::size_t>(domain.vertex_plex_id(vertex.id()));
        ids[at] = static_cast<PetscInt>(vertex.id());
        received[at] = domain.owns_vertex(vertex.id()) ? ids[at] : -1;
    }
    if (domain.is_distributed()) {
        REQUIRE(PetscSFBcastBegin(shared, MPIU_INT, ids.data(), received.data(), MPI_REPLACE) ==
                PETSC_SUCCESS);
        REQUIRE(PetscSFBcastEnd(shared, MPIU_INT, ids.data(), received.data(), MPI_REPLACE) ==
                PETSC_SUCCESS);
    }
    CHECK(received == ids);
}

/// Area of a group of faces over all the ranks.
double area(fall_n::Domain<3>& domain, const char* group)
{
    return sum(mesh::surface_area(domain.faces(group)));
}

} // namespace

TEST_CASE("the bisection cuts the longest axis in equal shares")
{
    std::vector<std::array<double, 2>> centers;
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 8; ++i)
            centers.push_back({1.0 * i, 1.0 * j});

    const auto two = mesh::bisect_centers<2>(centers, {}, 2);
    for (std::size_t e = 0; e < centers.size(); ++e)
        CHECK(two[e] == (centers[e][0] < 3.5 ? 0 : 1));

    for (const int num_parts : {1, 3, 4, 5, 16}) {
        CAPTURE(num_parts);
        const auto part = mesh::bisect_centers<2>(centers, {}, num_parts);
        const std::size_t share = centers.size() / static_cast<std::size_t>(num_parts);
        for (int p = 0; p < num_parts; ++p) {
            const auto count = static_cast<std::size_t>(std::ranges::count(part, p));
            CHECK(count >= std::max<std::size_t>(share, 1));
            CHECK(count <= share + 2);
        }
    }

    // One cell as heavy as the others together is a part by itself.
    std::vector<double> weights(centers.size(), 1.0);
    weights[0] = 15.0;
    const auto weighted = mesh::bisect_centers<2>(centers, weights, 2);
    CHECK(std::ranges::count(weighted, 0) == 1);
    CHECK(weighted[0] == 0);

    // More parts than cells leave parts without cells, and every cell has one.
    const auto many = mesh::bisect_centers<2>(std::span{centers}.first(3), {}, 7);
    CHECK(std::ranges::all_of(many, [](int p) { return p >= 0 && p < 7; }));
    CHECK(mesh::bisect_centers<2>({}, {}, 4).empty());
}

TEST_CASE("the bisection rejects input that does not fit")
{
    const std::vector<std::array<double, 1>> centers{{0.0}, {1.0}};
    const std::vector<double> three{1.0, 1.0, 1.0};
    const std::vector<double> negative{1.0, -1.0};
    CHECK_THROWS_AS(static_cast<void>(mesh::bisect_centers<1>(centers, {}, 0)), fall_n::Error);
    CHECK_THROWS_AS(static_cast<void>(mesh::bisect_centers<1>(centers, three, 2)), fall_n::Error);
    CHECK_THROWS_AS(static_cast<void>(mesh::bisect_centers<1>(centers, negative, 2)),
                    fall_n::Error);
}

TEST_CASE("each rank keeps its part of a mesh of hexahedra and bars")
{
    auto linear = mixed_mesh<mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(1);
    linear.build();
    check_parts(linear, 24 + 6, 3 * 3 * 7 + 1, 24 * 8 + 6 * 2);

    auto quadratic = mixed_mesh<mesh::Lagrange<3, 3, 3, 3>, fall_n::gauss::Legendre<3, 3, 3>>(2);
    quadratic.build();
    check_parts(quadratic, 24 + 12, 5 * 5 * 13 + 1, 24 * 27 + 12 * 2);

    double volume = 0.0;
    for (const auto& cell : quadratic.cells())
        if (cell.tdim() == 3)
            volume += cell.integrate([](auto) { return 1.0; });
    CHECK(sum(volume) == doctest::Approx(24.0).epsilon(1.0e-13));

    // The groups have the numbers of the whole mesh, also on a rank without cells of one.
    REQUIRE(quadratic.group_id("bars").has_value());
    CHECK(*quadratic.group_id("lower") == 1);
    CHECK(*quadratic.group_id("upper") == 2);
    CHECK(*quadratic.group_id("bars") == 3);
}

TEST_CASE("the program gives the partition or the weights")
{
    const int size = world_size();
    auto dealt = mixed_mesh<mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(1);
    std::vector<int> ranks(30);
    for (std::size_t e = 0; e < ranks.size(); ++e)
        ranks[e] = static_cast<int>(e) % size;
    dealt.set_partition(ranks);
    dealt.build();
    check_parts(dealt, 30, 64, 24 * 8 + 6 * 2);
    for (std::size_t e = 0; e < dealt.num_cells(); ++e)
        CHECK(ranks[dealt.global_cell_index(e)] == world_rank());

    // Every cell on the last rank: the others have a part without cells.
    auto lopsided = mixed_mesh<mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(1);
    lopsided.set_partition(std::vector<int>(30, size - 1));
    lopsided.build();
    check_parts(lopsided, 30, 64, 24 * 8 + 6 * 2);
    CHECK(lopsided.num_cells() == (world_rank() == size - 1 ? 30 : 0));

    auto weighted = mixed_mesh<mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(1);
    std::vector<double> weights(30, 0.0);
    std::fill_n(weights.begin(), 4, 1.0); // the cells of the first layer
    weighted.set_cell_weights(weights);
    weighted.build();
    check_parts(weighted, 30, 64, 24 * 8 + 6 * 2);

    if (size > 1) {
        auto wrong = mixed_mesh<mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(1);
        wrong.set_partition({0, 1});
        CHECK_THROWS_AS(wrong.build(), fall_n::Error);
        wrong.set_partition(std::vector<int>(30, size));
        CHECK_THROWS_AS(wrong.build(), fall_n::Error);
    }
}

TEST_CASE("the ranks share the faces of a group without repeating one")
{
    auto [domain, grid] = mesh::make_box({.width = 2.0,
                                          .height = 2.0,
                                          .length = 6.0,
                                          .num_cells_x = 2,
                                          .num_cells_y = 2,
                                          .num_cells_z = 6},
                                         PETSC_COMM_WORLD);
    CHECK(grid.num_nodes() == static_cast<int>(domain.num_global_nodes()));

    // Every plane across the box. Two ranks find the faces of the plane between their parts.
    for (int k = 0; k <= 6; ++k) {
        CAPTURE(k);
        domain.add_plane_faces("section", 2, 1.0 * k);
        CHECK(area(domain, "section") == doctest::Approx(4.0 * (k + 1)).epsilon(1.0e-13));
        CHECK(domain.has_faces("section"));
    }
    domain.add_plane_faces("section", 2, 3.0); // already there
    CHECK(area(domain, "section") == doctest::Approx(28.0).epsilon(1.0e-13));

    domain.add_plane_faces("nowhere", 2, 3.5);
    CHECK_FALSE(domain.has_faces("nowhere"));

    // The sides of a face are cells of this rank, and one of another rank is an error.
    std::size_t num_sides = 0;
    std::size_t num_cut = 0;
    for (std::size_t i = 0; i < domain.faces("section").size(); ++i) {
        try {
            num_sides += domain.face_sides("section", i).size();
        } catch (const fall_n::Error& error) {
            CHECK(error.kind() == fall_n::ErrorKind::unsupported);
            ++num_cut;
        }
    }
    CHECK(sum(num_sides) + 2 * sum(num_cut) == 48);
    if (world_size() == 1)
        CHECK(num_cut == 0);
    else
        CHECK(sum(num_cut) >= 4);
}

TEST_CASE("a face described before build goes with its cell")
{
    auto domain = mixed_mesh<mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(1);
    for (int k = 0; k <= 6; ++k)
        domain.add_plane_faces("section", 2, 1.0 * k);
    std::array<PetscInt, 4> across{0, 2, 60, 62}; // joins nodes of both ends of the box
    domain.add_face<mesh::Lagrange<3, 2, 2>>("across", fall_n::gauss::Legendre<2, 2>{}, 7,
                                             across.data());
    domain.build();
    CHECK(area(domain, "section") == doctest::Approx(28.0).epsilon(1.0e-13));
    CHECK(area(domain, "across") == doctest::Approx(2.0 * std::sqrt(4.0 + 36.0)).epsilon(1.0e-13));
    CHECK(domain.has_faces("across"));

    domain.add_plane_faces("section", 2, 3.0);
    CHECK(area(domain, "section") == doctest::Approx(28.0).epsilon(1.0e-13));
}

TEST_CASE("the calls that need the whole mesh come before build")
{
    auto domain = mixed_mesh<mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(1);
    domain.build();
    if (world_size() == 1) {
        CHECK(domain.owns_vertex(0));
        return;
    }
    using Bar = mesh::Lagrange<3, 2>;
    std::array<PetscInt, 2> bar{0, 9};
    CHECK_THROWS_AS(domain.add_node(6000, 0.0, 0.0, 0.0), fall_n::Error);
    CHECK_THROWS_AS(domain.add_cell<Bar>(fall_n::gauss::Legendre<2>{}, 99, bar.data()),
                    fall_n::Error);
    CHECK_THROWS_AS(domain.add_face<Bar>("edge", fall_n::gauss::Legendre<2>{}, 99, bar.data()),
                    fall_n::Error);
    CHECK_THROWS_AS(domain.sort_vertices(), fall_n::Error);
    CHECK_THROWS_AS(domain.set_partition({}), fall_n::Error);
    CHECK_THROWS_AS(domain.build(), fall_n::Error);

    // Some node of the mesh is on another rank, and the message says so.
    for (std::size_t id = 0; id < 63; ++id) {
        if (!domain.has_vertex(id)) {
            CHECK(domain.is_mesh_node(id));
            CHECK_THROWS_WITH_AS(static_cast<void>(domain.vertex(id)),
                                 doctest::Contains("on another rank"), fall_n::Error);
            break;
        }
    }
}

TEST_CASE("a domain is whole on each rank unless the program gives a communicator")
{
    auto [domain, grid] = mesh::make_box({.width = 1.0,
                                          .height = 1.0,
                                          .length = 1.0,
                                          .num_cells_x = 2,
                                          .num_cells_y = 2,
                                          .num_cells_z = 2});
    CHECK_FALSE(domain.is_distributed());
    CHECK(domain.num_cells() == 8);
    CHECK(domain.num_global_cells() == 8);
    CHECK(domain.global_cell_index(5) == 5);
    int size = 0;
    MPI_Comm_size(domain.comm(), &size);
    CHECK(size == 1);
}
