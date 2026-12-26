// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Checks the default of every field of the fiber placement structures of the reinforced-concrete
// sections, and that a patch and a bar set place the fibers as the field values say.

#include <array>
#include <utility>
#include <vector>

#include "doctest.h"

#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/rc/sections.hh>

TEST_CASE("FiberPatch defaults to one cell of zero size with an unknown role")
{
    CHECK(fall_n::rc::FiberPatch{} ==
          fall_n::rc::FiberPatch{.y = {0.0, 0.0},
                                 .z = {0.0, 0.0},
                                 .num_y = 1,
                                 .num_z = 1,
                                 .role = fall_n::mat::FiberRole::unknown});

    const fall_n::rc::BarSet bars{};
    CHECK(bars.positions.empty());
    CHECK(bars.area == 0.0);
    CHECK(bars.role == fall_n::mat::FiberRole::unknown);
}

TEST_CASE("a patch and a bar set place their fibers at the cell centroids and bar centers")
{
    std::vector<fall_n::mat::SectionFiber<fall_n::mat::AxialFibers>> fibers;
    const fall_n::mat::Prototype elastic{fall_n::mat::LinearElastic1D{1.0}};
    fall_n::rc::add_patch(fibers,
                          {.y = {-1.0, 1.0},
                           .z = {0.0, 3.0},
                           .num_y = 2,
                           .num_z = 3,
                           .role = fall_n::mat::FiberRole::confined},
                          elastic);
    REQUIRE(fibers.size() == 6);
    // the y index is the outer loop
    CHECK(fibers[0].place.y == -0.5);
    CHECK(fibers[0].place.z == 0.5);
    CHECK(fibers[1].place.z == 1.5);
    CHECK(fibers[3].place.y == 0.5);
    CHECK(fibers[5].place.area == 1.0);
    CHECK(fibers[5].role == fall_n::mat::FiberRole::confined);

    const std::array<std::pair<double, double>, 2> centers{{{0.1, 0.2}, {-0.1, -0.2}}};
    fall_n::rc::add_bars(fibers,
                         {.positions = centers, .area = 0.5, .role = fall_n::mat::FiberRole::steel},
                         elastic);
    REQUIRE(fibers.size() == 8);
    CHECK(fibers[6].place.y == 0.1);
    CHECK(fibers[7].place.z == -0.2);
    CHECK(fibers[7].place.area == 0.5);
    CHECK(fibers[7].role == fall_n::mat::FiberRole::steel);

    // The fibers of a patch and of a bar set share one material: a section evaluates the eight
    // over one law.
    const fall_n::mat::SectionLayout<fall_n::mat::Timoshenko3D, fall_n::mat::ShearTorsion,
                                     fall_n::mat::AxialFibers>
        section{{}, fibers};
    CHECK(section.num_fibers() == 8);
    CHECK(section.num_materials() == 1);
}
