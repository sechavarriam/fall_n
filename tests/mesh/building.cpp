// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for building domain construction with rectangular cutouts (L shapes and setbacks).

#include <cmath>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/mesh/building.hh>

// ─────────────────────────────────────────────────────────────────────
//  Rectangular building (no cutout), the baseline
// ─────────────────────────────────────────────────────────────────────
TEST_CASE("rectangular baseline building")
{
    auto [domain, grid] = fall_n::mesh::make_building({
        .x_axes = {0.0, 6.0, 12.0, 18.0},
        .y_axes = {0.0, 5.0, 10.0},
        .num_stories = 3,
        .story_height = 3.2,
    });

    // 4×3 grid, 3 stories → 4 levels × 12 nodes/level = 48 nodes
    CHECK(grid.num_nodes() == 48);

    // Columns: 3 stories × 12 intersections = 36
    CHECK(grid.num_columns() == 36);

    // Beams per level: (3 X-beams × 3 Y-rows) + (2 Y-beams × 4 X-cols) = 9 + 8 = 17
    // × 3 stories = 51
    CHECK(grid.num_beams() == 51);

    // Slabs: 3 stories × 3 bays_x × 2 bays_y = 18
    CHECK(grid.num_slabs() == 18);

    // All nodes are active
    CHECK(!grid.has_cutout());

    // Domain element count = columns + beams + slabs
    std::size_t expected_elements = 36 + 51 + 18;
    CHECK(domain.num_cells() == expected_elements);
}

// ─────────────────────────────────────────────────────────────────────
//  L-shaped building, upper-right corner cut out
// ─────────────────────────────────────────────────────────────────────
TEST_CASE("L-shaped building with a corner cutout")
{
    // Grid: 4 x-axes × 3 y-axes = 3 bays_x × 2 bays_y per floor
    // Cutout: bay (2, 1) removed at all stories (above_story = 0)
    //
    //   Plan view (bays):
    //     y=1 ┌──┬──┐XX│    ← bay (2,1) removed
    //     y=0 ├──┼──┼──┤
    //         └──┴──┴──┘
    //        x=0  1  2
    //
    auto [domain, grid] = fall_n::mesh::make_building({
        .x_axes = {0.0, 6.0, 12.0, 18.0},
        .y_axes = {0.0, 5.0, 10.0},
        .num_stories = 3,
        .story_height = 3.2,
        .cutout_x_start = 2,
        .cutout_x_end = 3,
        .cutout_y_start = 1,
        .cutout_y_end = 2,
    });

    CHECK(grid.has_cutout());

    // Bay activity
    CHECK(grid.is_bay_active(0, 0, 1));
    CHECK(grid.is_bay_active(2, 0, 1));
    CHECK(grid.is_bay_active(0, 1, 1));
    CHECK(grid.is_bay_active(1, 1, 1));
    CHECK(!grid.is_bay_active(2, 1, 1));

    // A node is active when any adjacent bay (bx ∈ {ix-1, ix}, by ∈ {iy-1, iy}) is.
    // Node (3, 2): (2,1) is cut and the other bays are out of range → inactive.
    CHECK(!grid.is_node_active(3, 2, 1));

    // Node (2, 2): bx ∈ {1, 2}, by ∈ {1, 2}; (1,1) is active → active
    CHECK(grid.is_node_active(2, 2, 1));

    // Node (2, 1): bx ∈ {1, 2}, by ∈ {0, 1}; (1,0) is active → active
    CHECK(grid.is_node_active(2, 1, 1));

    // Node (3, 1): bx ∈ {2, 3}, by ∈ {0, 1}; (2,0) is active → active
    CHECK(grid.is_node_active(3, 1, 1));

    // Ground-level nodes mirror level 1
    CHECK(!grid.is_node_active(3, 2, 0));
    CHECK(grid.is_node_active(2, 2, 0));

    // With 1 bay removed, 5 active bays per floor:
    // Slabs: 3 stories × 5 bays = 15
    CHECK(grid.num_slabs() == 15);

    // Active nodes per floor: 12 - 1 (node 3,2) = 11
    // Levels: 4 × 11 = 44
    CHECK(grid.num_nodes() == 44);

    // Columns: 3 stories × 11 active node positions = 33
    CHECK(grid.num_columns() == 33);

    // Total elements in domain = columns + beams + slabs
    std::size_t expected = grid.num_columns() + grid.num_beams() + grid.num_slabs();
    INFO(grid.num_columns() << " cols + " << grid.num_beams() << " beams + " << grid.num_slabs()
                            << " slabs = " << expected);
    CHECK(domain.num_cells() == expected);

    // The removed node ID appears in no element
    PetscInt removed_id = grid.node_id(3, 2, 1);
    bool found_removed = false;
    for (std::size_t i = 0; i < domain.num_cells(); ++i) {
        const auto& elem = domain.cell(i);
        for (std::size_t j = 0; j < elem.num_nodes(); ++j)
            if (elem.node_id(j) == removed_id)
                found_removed = true;
    }
    CHECK(!found_removed);
}

// ─────────────────────────────────────────────────────────────────────
//  Setback building, cutout only above story 2
// ─────────────────────────────────────────────────────────────────────
TEST_CASE("setback building with a cutout above story 2")
{
    // 3 x-axes × 2 y-axes → 2 bays_x × 1 bay_y, 4 stories
    // Below story 2: full rectangle (2 bays), above: 1 bay removed
    //
    //   Stories 3-4:   ┌──┐    (1 bay)
    //   Stories 1-2:   ├──┼──┤  (2 bays)
    //
    auto [domain, grid] = fall_n::mesh::make_building({
        .x_axes = {0.0, 5.0, 10.0},
        .y_axes = {0.0, 6.0},
        .num_stories = 4,
        .story_height = 3.0,
        .cutout_x_start = 1,
        .cutout_x_end = 2,
        .cutout_y_start = 0,
        .cutout_y_end = 1,
        .cutout_above_story = 2,
    });

    // Levels 0-2: full rectangle (6 nodes each); levels 3-4: 4 nodes each
    // Total: 3×6 + 2×4 = 18 + 8 = 26
    CHECK(grid.num_nodes() == 26);

    // Bay activity at level 2 (within threshold)
    CHECK(grid.is_bay_active(1, 0, 2));
    // Bay activity at level 3 (above threshold)
    CHECK(!grid.is_bay_active(1, 0, 3));
    CHECK(grid.is_bay_active(0, 0, 3));

    // Slabs: stories 1-2 have 2 bays each, stories 3-4 have 1 bay each
    // = 2×2 + 2×1 = 6
    CHECK(grid.num_slabs() == 6);

    std::size_t expected = grid.num_columns() + grid.num_beams() + grid.num_slabs();
    INFO(grid.num_columns() << " cols + " << grid.num_beams() << " beams + " << grid.num_slabs()
                            << " slabs");
    CHECK(domain.num_cells() == expected);
}

// ─────────────────────────────────────────────────────────────────────
//  Larger L shape, 2×1 bay cutout in a 5×4 grid
// ─────────────────────────────────────────────────────────────────────
TEST_CASE("large L-shaped building")
{
    // 5×4 grid → 4 bays_x × 3 bays_y = 12 bays per floor
    // Cutout: bays [2,4) × [2,3) = 2 bays removed per floor
    // Active bays per floor: 12 - 2 = 10
    //
    //   y=2  ┌──┬──┐XX│XX│    ← bays (2,2), (3,2) removed
    //   y=1  ├──┼──┼──┼──┤
    //   y=0  ├──┼──┼──┼──┤
    //        └──┴──┴──┴──┘
    //       x=0  1  2  3
    //
    auto [domain, grid] = fall_n::mesh::make_building({
        .x_axes = {0.0, 5.0, 10.0, 15.0, 20.0},
        .y_axes = {0.0, 5.0, 10.0, 15.0},
        .num_stories = 2,
        .story_height = 3.5,
        .cutout_x_start = 2,
        .cutout_x_end = 4,
        .cutout_y_start = 2,
        .cutout_y_end = 3,
    });

    // Slabs: 2 stories × 10 active bays = 20
    CHECK(grid.num_slabs() == 20);

    // Node (4, 3): upper-right corner, bx ∈ {3,4}, by ∈ {2,3}
    // (3,2) is cut, others out of range → inactive
    CHECK(!grid.is_node_active(4, 3, 1));

    // Node (2, 3): bx ∈ {1,2}, by ∈ {2,3}
    // (1,2) is active → active
    CHECK(grid.is_node_active(2, 3, 1));

    std::size_t expected = grid.num_columns() + grid.num_beams() + grid.num_slabs();
    INFO(grid.num_columns() << " cols + " << grid.num_beams() << " beams + " << grid.num_slabs()
                            << " slabs = " << expected);
    CHECK(domain.num_cells() == expected);
}

// ─────────────────────────────────────────────────────────────────────
//  Beam count for an L shape
// ─────────────────────────────────────────────────────────────────────
TEST_CASE("beam count of an L-shaped building")
{
    // 3×3 grid → 2 bays_x × 2 bays_y = 4 bays, remove 1 → 3 active
    //
    //   y=1  ┌──┐XX│    (bay(1,1) cut)
    //   y=0  ├──┼──┤
    //        └──┴──┘
    //       x=0  1
    //
    auto [domain, grid] = fall_n::mesh::make_building({
        .x_axes = {0.0, 5.0, 10.0},
        .y_axes = {0.0, 5.0, 10.0},
        .num_stories = 1,
        .story_height = 3.0,
        .cutout_x_start = 1,
        .cutout_x_end = 2,
        .cutout_y_start = 1,
        .cutout_y_end = 2,
    });

    // Node (2,2) is inactive (bx ∈ {1,2}, by ∈ {1,2}: (1,1) is cut, rest out of range)
    CHECK(!grid.is_node_active(2, 2, 1));

    // Active nodes at level 1: all 9 except (2,2) = 8, and level 0 mirrors level 1
    CHECK(grid.num_nodes() == 16);

    // Slabs = 1 × 3 = 3
    CHECK(grid.num_slabs() == 3);

    // X-beams at level 1:
    //   iy=0: (0,0)→(1,0) ✓, (1,0)→(2,0) ✓  → 2
    //   iy=1: (0,1)→(1,1) ✓ (both active), (1,1)→(2,1) ✓  → 2
    //   iy=2: (0,2)→(1,2) ✓ (both active), (1,2)→(2,2)? (2,2) inactive → skip → 1
    // X-beams: 2 + 2 + 1 = 5
    //
    // Y-beams at level 1:
    //   ix=0: (0,0)→(0,1) ✓, (0,1)→(0,2) ✓  → 2
    //   ix=1: (1,0)→(1,1) ✓, (1,1)→(1,2) ✓  → 2
    //   ix=2: (2,0)→(2,1) ✓, (2,1)→(2,2)? (2,2) inactive → skip → 1
    // Y-beams: 2 + 2 + 1 = 5
    //
    // Total beams = 10
    CHECK(grid.num_beams() == 10);

    // Columns: only 8 active nodes → 8 columns (1 story)
    CHECK(grid.num_columns() == 8);

    std::size_t expected = 8 + 10 + 3;
    CHECK(domain.num_cells() == expected);
}

TEST_CASE("Timoshenko N=4 frame domain with Lobatto stations")
{
    auto [domain, grid] = fall_n::mesh::make_building({
        .x_axes = {0.0, 6.0},
        .y_axes = {0.0, 5.0},
        .num_stories = 1,
        .story_height = 3.2,
        .slab_group = "",
        .frame = fall_n::mesh::FrameCell::line4,
    });

    const std::size_t frame_elements = grid.num_columns() + grid.num_beams();
    CHECK(domain.num_cells() == frame_elements);
    // The domain owns two interior nodes per frame element.
    CHECK(domain.num_nodes() == static_cast<std::size_t>(grid.num_nodes()) + 2U * frame_elements);

    bool all_frame_elements_have_four_nodes = true;
    bool all_frame_elements_have_three_ips = true;
    for (const auto& elem : domain.cells()) {
        all_frame_elements_have_four_nodes =
            all_frame_elements_have_four_nodes && elem.num_nodes() == 4;
        all_frame_elements_have_three_ips =
            all_frame_elements_have_three_ips && elem.num_points() == 3;
    }
    CHECK(all_frame_elements_have_four_nodes);
    // Each frame geometry uses three Lobatto stations.
    CHECK(all_frame_elements_have_three_ips);
}
