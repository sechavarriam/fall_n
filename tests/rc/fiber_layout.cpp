// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the fiber layout of the RC column section of rc::place_fibers: counts, area partition,
// symmetry and mesh profiles.

#include <algorithm>
#include <array>
#include <cmath>
#include <ranges>
#include <tuple>
#include <vector>

#include "doctest.h"

#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/rc/ColumnSpec.hh>

// Passes when |a - b| <= tol and prints both values on failure.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

namespace {

[[nodiscard]] fall_n::rc::ColumnSpec make_spec()
{
    return {
        .b = 0.25,
        .h = 0.25,
        .cover = 0.03,
        .bar_diameter = 0.016,
        .tie_spacing = 0.08,
        .fpc = 30.0,
        .nu = 0.20,
        .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
        .tie_fy = 420.0,
        .rho_s = 0.015,
        .ky = 5.0 / 6.0,
        .kz = 5.0 / 6.0,
    };
}

} // namespace

TEST_CASE("layout count and area partition")
{
    const auto spec = make_spec();
    const auto layout = fall_n::rc::place_fibers(spec);

    CHECK(layout.size() == 92);

    double concrete_area = 0.0;
    double steel_area = 0.0;
    std::size_t steel_count = 0;
    for (const auto& fiber : layout) {
        if (fiber.role == fall_n::mat::FiberRole::steel) {
            steel_area += fiber.area;
            ++steel_count;
        } else {
            concrete_area += fiber.area;
        }
    }

    CHECK(steel_count == 8);
    CHECK_WITHIN(concrete_area, spec.b * spec.h, 1e-14);
    CHECK_WITHIN(steel_area, 8.0 * fall_n::rc::bar_area(spec), 1e-14);
}

TEST_CASE("reference steel area summary matches the layout")
{
    const auto spec = make_spec();
    const auto reference = fall_n::rc::steel_area(fall_n::rc::ReferenceColumn{
        .section_b_m = spec.b,
        .section_h_m = spec.h,
        .cover_m = spec.cover,
        .bar_diameter_m = spec.bar_diameter,
        .tie_spacing_m = spec.tie_spacing,
        .concrete_fpc_mpa = spec.fpc,
        .concrete_nu = spec.nu,
        .steel = spec.steel,
        .tie_fy_mpa = spec.tie_fy,
        .rho_s = spec.rho_s,
        .ky = spec.ky,
        .kz = spec.kz,
    });

    CHECK(reference.num_bars == 8);
    CHECK_WITHIN(reference.bar, fall_n::rc::bar_area(spec), 1e-14);
    CHECK_WITHIN(reference.total, 8.0 * fall_n::rc::bar_area(spec), 1e-14);
    CHECK_WITHIN(reference.gross, spec.b * spec.h, 1e-14);
    CHECK_WITHIN(reference.ratio, reference.total / reference.gross, 1e-14);
}

TEST_CASE("layout is symmetric about the centroid")
{
    const auto spec = make_spec();
    const auto layout = fall_n::rc::place_fibers(spec);

    double first_moment_y = 0.0;
    double first_moment_z = 0.0;
    for (const auto& fiber : layout) {
        first_moment_y += fiber.area * fiber.y;
        first_moment_z += fiber.area * fiber.z;
    }

    CHECK_WITHIN(first_moment_y, 0.0, 1e-14);
    CHECK_WITHIN(first_moment_z, 0.0, 1e-14);
}

TEST_CASE("material builder matches the canonical layout geometry")
{
    const auto spec = make_spec();
    const auto layout = fall_n::rc::place_fibers(spec);
    const auto fibers =
        fall_n::rc::make_fibers(spec, fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{1.0}},
                                fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{2.0}},
                                fall_n::mat::Prototype{fall_n::mat::LinearElastic1D{3.0}});

    REQUIRE(layout.size() == fibers.size());

    auto canonical = std::vector<std::tuple<double, double, double>>{};
    auto built = std::vector<std::tuple<double, double, double>>{};
    canonical.reserve(layout.size());
    built.reserve(fibers.size());

    for (const auto& fiber : layout) {
        canonical.emplace_back(fiber.y, fiber.z, fiber.area);
    }
    for (const auto& fiber : fibers) {
        built.emplace_back(fiber.place.y, fiber.place.z, fiber.place.area);
    }

    std::ranges::sort(canonical);
    std::ranges::sort(built);

    for (std::size_t i = 0; i < canonical.size(); ++i) {
        CHECK_WITHIN(std::get<0>(canonical[i]), std::get<0>(built[i]), 1e-14);
        CHECK_WITHIN(std::get<1>(canonical[i]), std::get<1>(built[i]), 1e-14);
        CHECK_WITHIN(std::get<2>(canonical[i]), std::get<2>(built[i]), 1e-14);
    }
}

TEST_CASE("patch partition counts")
{
    const auto spec = make_spec();
    const auto patches = fall_n::rc::make_patches(spec);

    const auto cells_per_patch = [](const auto& patch) {
        return static_cast<std::size_t>(patch.ny * patch.nz);
    };

    CHECK(cells_per_patch(patches[0]) == 16);
    CHECK(cells_per_patch(patches[1]) == 16);
    CHECK(cells_per_patch(patches[2]) == 8);
    CHECK(cells_per_patch(patches[3]) == 8);
    CHECK(cells_per_patch(patches[4]) == 36);
}

TEST_CASE("beam bars are three at the bottom and three at the top, at the cover")
{
    // The girder fibre section and a local model that stands for a girder read the same layout,
    // centred at the cover from each face and symmetric about the centroid.
    fall_n::rc::BeamSpec spec{};
    spec.b = 0.30;
    spec.h = 0.60;
    spec.cover = 0.04;
    spec.bar_diameter = 0.016;
    const auto bars = fall_n::rc::place_bars(spec);

    REQUIRE(bars.size() == 6);
    int top = 0;
    int bottom = 0;
    double sum_y = 0.0;
    double sum_z = 0.0;
    for (const auto& [y, z] : bars) {
        if (std::abs(z - 0.26) < 1e-14) {
            ++top;
        }
        if (std::abs(z + 0.26) < 1e-14) {
            ++bottom;
        }
        CHECK((std::abs(y) < 1e-14 || std::abs(std::abs(y) - 0.11) < 1e-14));
        sum_y += y;
        sum_z += z;
    }
    CHECK(top == 3);
    CHECK(bottom == 3);
    CHECK(std::abs(sum_y) < 1e-14);
    CHECK(std::abs(sum_z) < 1e-14);
}

TEST_CASE("section mesh profiles preserve area and rebar layout")
{
    const auto reference_spec = make_spec();
    const auto reference_bars = fall_n::rc::place_bars(reference_spec);
    const auto ref_bar_area = fall_n::rc::bar_area(reference_spec);

    const auto meshes = std::array{
        fall_n::rc::FiberGrid::coarse(),
        fall_n::rc::FiberGrid{},
        fall_n::rc::FiberGrid::fine(),
        fall_n::rc::FiberGrid::ultra_fine(),
    };

    for (const auto& mesh : meshes) {
        auto spec = reference_spec;
        spec.grid = mesh;
        const auto layout = fall_n::rc::place_fibers(spec);

        CHECK(layout.size() == fall_n::rc::num_fibers(spec));

        double concrete_area = 0.0;
        double steel_area = 0.0;
        double first_moment_y = 0.0;
        double first_moment_z = 0.0;
        auto bars = std::vector<std::tuple<double, double, double>>{};
        for (const auto& fiber : layout) {
            first_moment_y += fiber.area * fiber.y;
            first_moment_z += fiber.area * fiber.z;
            if (fiber.role == fall_n::mat::FiberRole::steel) {
                steel_area += fiber.area;
                bars.emplace_back(fiber.y, fiber.z, fiber.area);
            } else {
                concrete_area += fiber.area;
            }
        }

        REQUIRE(bars.size() == reference_bars.size());
        CHECK_WITHIN(concrete_area, spec.b * spec.h, 1e-14);
        CHECK_WITHIN(steel_area, 8.0 * ref_bar_area, 1e-14);
        CHECK_WITHIN(first_moment_y, 0.0, 1e-14);
        CHECK_WITHIN(first_moment_z, 0.0, 1e-14);

        auto expected_bars = std::vector<std::tuple<double, double, double>>{};
        expected_bars.reserve(reference_bars.size());
        for (const auto& [y, z] : reference_bars) {
            expected_bars.emplace_back(y, z, ref_bar_area);
        }
        std::ranges::sort(bars);
        std::ranges::sort(expected_bars);
        for (std::size_t i = 0; i < bars.size(); ++i) {
            CHECK_WITHIN(std::get<0>(bars[i]), std::get<0>(expected_bars[i]), 1e-14);
            CHECK_WITHIN(std::get<1>(bars[i]), std::get<1>(expected_bars[i]), 1e-14);
            CHECK_WITHIN(std::get<2>(bars[i]), std::get<2>(expected_bars[i]), 1e-14);
        }
    }
}

TEST_CASE("bars by faces are evenly spaced, corners counted once")
{
    // Four bars on each face normal to z and three on each face normal to y: the corners, two
    // more at the bottom and at the top, and one at mid-height of each side.
    const fall_n::rc::FaceBars layout{.b = 0.30, .h = 0.50, .cover = 0.05, .num_y = 4, .num_z = 3};
    const auto bars = fall_n::rc::place_bars(layout);
    const std::vector<std::pair<double, double>> expected{
        {-0.1, -0.2}, {-0.1 / 3.0, -0.2}, {0.1 / 3.0, -0.2}, {0.1, -0.2}, // bottom
        {-0.1, 0.2},  {-0.1 / 3.0, 0.2},  {0.1 / 3.0, 0.2},  {0.1, 0.2},  // top
        {-0.1, 0.0},  {0.1, 0.0},                                         // sides
    };
    REQUIRE(bars.size() == expected.size());
    for (std::size_t i = 0; i < bars.size(); ++i) {
        INFO("bar " << i);
        CHECK_WITHIN(bars[i].first, expected[i].first, 1e-15);
        CHECK_WITHIN(bars[i].second, expected[i].second, 1e-15);
    }

    // Three bars per face is the eight-bar column layout of ColumnSpec, in another order.
    auto column = make_spec();
    column.num_bars = 8;
    auto by_faces = fall_n::rc::place_bars(fall_n::rc::FaceBars{
        .b = column.b, .h = column.h, .cover = column.cover, .num_y = 3, .num_z = 3});
    auto reference = fall_n::rc::place_bars(column);
    std::ranges::sort(by_faces);
    std::ranges::sort(reference);
    REQUIRE(by_faces.size() == reference.size());
    for (std::size_t i = 0; i < reference.size(); ++i) {
        CHECK_WITHIN(by_faces[i].first, reference[i].first, 1e-15);
        CHECK_WITHIN(by_faces[i].second, reference[i].second, 1e-15);
    }

    // Corner bars only, and a face with fewer than its two corners.
    CHECK(fall_n::rc::place_bars(fall_n::rc::FaceBars{.b = 0.3, .h = 0.3, .cover = 0.03}).size() ==
          4);
    CHECK_THROWS_AS(static_cast<void>(fall_n::rc::place_bars(
                        fall_n::rc::FaceBars{.b = 0.3, .h = 0.3, .num_y = 1})),
                    fall_n::Error);
}
