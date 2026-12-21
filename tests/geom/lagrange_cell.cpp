// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the sub-entity topology of Lagrangian cells: face, edge and vertex counts and node indices.

#include <cstddef>
#include <array>

#include "doctest.h"

#include <fall_n/geom/LagrangeCell.hh>

// Compile-time facts are checked with static_assert; the runtime checks repeat them and
// cross-check the face tables against the ones hard-coded in Domain.hh.

using namespace fall_n::geom;

// ── 1D cells: geom::LagrangeCell<2> (linear) and <3> (quadratic) ─────────
TEST_CASE("1D sub-entity counts")
{
    using Cell2 = LagrangeCell<2>;
    using Cell3 = LagrangeCell<3>;

    // Vertices (codim 1 in 1D) = 2 endpoints
    static_assert(Cell2::num_faces == 2);
    static_assert(Cell3::num_faces == 2);

    // Vertices (codim dim=1)
    static_assert(Cell2::num_corners == 2);
    static_assert(Cell3::num_corners == 2);

    CHECK(Cell2::num_faces == 2);
    CHECK(Cell3::num_faces == 2);
    CHECK(Cell2::num_corners == 2);
}

TEST_CASE("1D face node indices")
{
    using Cell2 = LagrangeCell<2>;

    // Face 0: axis 0 fixed at side 0 → node 0
    constexpr auto f0 = Cell2::face_nodes(0);
    static_assert(f0.size == 1 && f0.indices[0] == 0);

    // Face 1: axis 0 fixed at side 1 → node 1
    constexpr auto f1 = Cell2::face_nodes(1);
    static_assert(f1.size == 1 && f1.indices[0] == 1);

    CHECK(f0.size == 1);
    CHECK(f0.indices[0] == 0);
    CHECK(f1.size == 1);
    CHECK(f1.indices[0] == 1);
}

// ── 2D cells: geom::LagrangeCell<2,2> (Q4) and <3,3> (Q9) ───────────────
TEST_CASE("2D sub-entity counts")
{
    using Q4 = LagrangeCell<2, 2>;
    using Q9 = LagrangeCell<3, 3>;

    // Faces (codim 1 in 2D) = 4 edges
    static_assert(Q4::num_faces == 4);
    static_assert(Q9::num_faces == 4);

    // Vertices
    static_assert(Q4::num_corners == 4);
    static_assert(Q9::num_corners == 4);

    CHECK(Q4::num_faces == 4);
    CHECK(Q9::num_faces == 4);
    CHECK(Q4::num_corners == 4);
    CHECK(Q9::num_corners == 4);
}

TEST_CASE("2D face node indices")
{
    using Q4 = LagrangeCell<2, 2>;

    // column-major: flat = ix + 2*iy
    // Face 0: axis 0 fixed, side 0 → ix=0 → nodes: iy=0→0, iy=1→2  == {0,2}
    constexpr auto f0 = Q4::face_nodes(0);
    static_assert(f0.size == 2 && f0.indices[0] == 0 && f0.indices[1] == 2);

    // Face 1: axis 0 fixed, side 1 → ix=1 → nodes: iy=0→1, iy=1→3  == {1,3}
    constexpr auto f1 = Q4::face_nodes(1);
    static_assert(f1.size == 2 && f1.indices[0] == 1 && f1.indices[1] == 3);

    // Face 2: axis 1 fixed, side 0 → iy=0 → nodes: ix=0→0, ix=1→1  == {0,1}
    constexpr auto f2 = Q4::face_nodes(2);
    static_assert(f2.size == 2 && f2.indices[0] == 0 && f2.indices[1] == 1);

    // Face 3: axis 1 fixed, side 1 → iy=1 → nodes: ix=0→2, ix=1→3  == {2,3}
    constexpr auto f3 = Q4::face_nodes(3);
    static_assert(f3.size == 2 && f3.indices[0] == 2 && f3.indices[1] == 3);

    CHECK(f0.size == 2);
    CHECK(f0.indices[0] == 0);
    CHECK(f0.indices[1] == 2);
    CHECK(f1.size == 2);
    CHECK(f1.indices[0] == 1);
    CHECK(f1.indices[1] == 3);
    CHECK(f2.size == 2);
    CHECK(f2.indices[0] == 0);
    CHECK(f2.indices[1] == 1);
    CHECK(f3.size == 2);
    CHECK(f3.indices[0] == 2);
    CHECK(f3.indices[1] == 3);
}

// ── 3D Hex8: geom::LagrangeCell<2,2,2> – cross-check with Domain.hh tables ──
TEST_CASE("Hex8 sub-entity counts")
{
    using Hex8 = LagrangeCell<2, 2, 2>;

    static_assert(Hex8::num_faces == 6);
    static_assert(Hex8::num_corners == 8);

    CHECK(Hex8::num_faces == 6);
    CHECK(Hex8::num_corners == 8);
}

TEST_CASE("Hex8 faces match the Domain.hh tables")
{
    using Hex8 = LagrangeCell<2, 2, 2>;

    // Face tables hard-coded in Domain.hh (column-major: flat = ix + 2*iy + 4*iz)
    static constexpr std::size_t expected[6][4] = {
        {0, 2, 4, 6}, // ξ=-1 (ix=0)
        {1, 3, 5, 7}, // ξ=+1 (ix=1)
        {0, 1, 4, 5}, // η=-1 (iy=0)
        {2, 3, 6, 7}, // η=+1 (iy=1)
        {0, 1, 2, 3}, // ζ=-1 (iz=0)
        {4, 5, 6, 7}, // ζ=+1 (iz=1)
    };

    for (std::size_t f = 0; f < 6; ++f) {
        constexpr std::array faces = {
            Hex8::face_nodes(0), Hex8::face_nodes(1), Hex8::face_nodes(2),
            Hex8::face_nodes(3), Hex8::face_nodes(4), Hex8::face_nodes(5),
        };

        REQUIRE(faces[f].size == 4);
        for (std::size_t k = 0; k < 4; ++k) {
            INFO("Hex8 face " << f << " node " << k);
            CHECK(faces[f].indices[k] == expected[f][k]);
        }
    }
}

// ── 3D Hex27: geom::LagrangeCell<3,3,3> – cross-check with Domain.hh ────
TEST_CASE("Hex27 sub-entity counts")
{
    using Hex27 = LagrangeCell<3, 3, 3>;

    static_assert(Hex27::num_faces == 6);
    static_assert(Hex27::num_corners == 8);

    // Each face of hex27 has 3x3 = 9 nodes
    constexpr auto f0 = Hex27::face_nodes(0);
    static_assert(f0.size == 9);

    CHECK(Hex27::num_faces == 6);
    CHECK(Hex27::num_corners == 8);
    CHECK(f0.size == 9);
}

TEST_CASE("Hex27 faces match the Domain.hh tables")
{
    using Hex27 = LagrangeCell<3, 3, 3>;

    // Face tables hard-coded in Domain.hh (flat = ix + 3*iy + 9*iz)
    static constexpr std::size_t expected[6][9] = {
        {0, 3, 6, 9, 12, 15, 18, 21, 24},     // ξ=-1 (ix=0)
        {2, 5, 8, 11, 14, 17, 20, 23, 26},    // ξ=+1 (ix=2)
        {0, 1, 2, 9, 10, 11, 18, 19, 20},     // η=-1 (iy=0)
        {6, 7, 8, 15, 16, 17, 24, 25, 26},    // η=+1 (iy=2)
        {0, 1, 2, 3, 4, 5, 6, 7, 8},          // ζ=-1 (iz=0)
        {18, 19, 20, 21, 22, 23, 24, 25, 26}, // ζ=+1 (iz=2)
    };

    constexpr std::array faces = {
        Hex27::face_nodes(0), Hex27::face_nodes(1), Hex27::face_nodes(2),
        Hex27::face_nodes(3), Hex27::face_nodes(4), Hex27::face_nodes(5),
    };

    for (std::size_t f = 0; f < 6; ++f) {
        REQUIRE(faces[f].size == 9);
        for (std::size_t k = 0; k < 9; ++k) {
            INFO("Hex27 face " << f << " node " << k);
            CHECK(faces[f].indices[k] == expected[f][k]);
        }
    }
}

// ── Face sub-dimensions ──────────────────────────────────────────────────
TEST_CASE("face sub-dimensions")
{
    using Hex8 = LagrangeCell<2, 2, 2>;
    using Hex27 = LagrangeCell<3, 3, 3>;

    // Hex8 face 0: axis 0 fixed → free axes are (1,2) with dims (2,2)
    constexpr auto sd8 = Hex8::face_extents(0);
    static_assert(sd8.num_free == 2);
    static_assert(sd8.free_extents[0] == 2 && sd8.free_extents[1] == 2);

    // Hex27 face 0: axis 0 fixed → free axes are (1,2) with dims (3,3)
    constexpr auto sd27 = Hex27::face_extents(0);
    static_assert(sd27.num_free == 2);
    static_assert(sd27.free_extents[0] == 3 && sd27.free_extents[1] == 3);

    CHECK(sd8.num_free == 2);
    CHECK(sd8.free_extents[0] == 2);
    CHECK(sd8.free_extents[1] == 2);
    CHECK(sd27.num_free == 2);
    CHECK(sd27.free_extents[0] == 3);
    CHECK(sd27.free_extents[1] == 3);
}

// ── 3D edge subentities (codim 2) ───────────────────────────────────────
TEST_CASE("Hex8 edges")
{
    using Hex8 = LagrangeCell<2, 2, 2>;
    using Edges = Hex8::subentity_type<1>;

    // Codim 2 in 3D: C(3,2)*2^2 = 3*4 = 12 edges
    static_assert(Edges::count == 12);
    CHECK(Edges::count == 12);

    // Each edge has 2 nodes for linear hex
    constexpr auto e0 = Edges::node_indices(0);
    static_assert(e0.size == 2);
    CHECK(e0.size == 2);
}

TEST_CASE("Hex27 edges")
{
    using Hex27 = LagrangeCell<3, 3, 3>;
    using Edges = Hex27::subentity_type<1>;

    // 12 edges for 3D
    static_assert(Edges::count == 12);
    CHECK(Edges::count == 12);

    // Each edge of hex27 has 3 nodes (quadratic)
    constexpr auto e0 = Edges::node_indices(0);
    static_assert(e0.size == 3);
    CHECK(e0.size == 3);
}

// ── Vertex subentities ──────────────────────────────────────────────────
TEST_CASE("Hex8 vertices")
{
    using Hex8 = LagrangeCell<2, 2, 2>;

    // 8 vertices, each is 1 node
    static_assert(Hex8::corners_type::count == 8);

    // Vertex 0: all axes fixed at side 0 → node 0
    constexpr auto v0 = Hex8::corners_type::node_indices(0);
    static_assert(v0.size == 1 && v0.indices[0] == 0);

    // Vertex 7 (binary 111): all axes at side 1 → node 7
    constexpr auto v7 = Hex8::corners_type::node_indices(7);
    static_assert(v7.size == 1 && v7.indices[0] == 7);

    CHECK(v0.size == 1);
    CHECK(v0.indices[0] == 0);
    CHECK(v7.size == 1);
    CHECK(v7.indices[0] == 7);
}

// ── Non-uniform cell: geom::LagrangeCell<2,3> ───────────────────────────
TEST_CASE("non-uniform 2x3 cell")
{
    using Cell = LagrangeCell<2, 3>;

    // 2D: codim-1 = 4 edges, codim-2 = 4 vertices
    static_assert(Cell::num_faces == 4);
    static_assert(Cell::num_corners == 4);

    // Face 0: axis 0 fixed, side 0 → ix=0 → free axis iy with dim 3 → nodes: 0,2,4
    // flat = ix + 2*iy: {0, 2, 4}
    constexpr auto f0 = Cell::face_nodes(0);
    static_assert(f0.size == 3);
    static_assert(f0.indices[0] == 0 && f0.indices[1] == 2 && f0.indices[2] == 4);

    // Face 2: axis 1 fixed, side 0 → iy=0 → free axis ix with dim 2 → nodes: 0,1
    constexpr auto f2 = Cell::face_nodes(2);
    static_assert(f2.size == 2);
    static_assert(f2.indices[0] == 0 && f2.indices[1] == 1);

    // The runtime checks cover the sizes only; the indices are checked above.
    CHECK(f0.size == 3);
    CHECK(f2.size == 2);
}
