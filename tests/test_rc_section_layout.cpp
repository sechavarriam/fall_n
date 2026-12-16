// Tests the canonical RC column fiber layout: counts, area partition, symmetry and mesh profiles.

#include <algorithm>
#include <array>
#include <cmath>
#include <ranges>
#include <tuple>
#include <vector>

#include "doctest.h"

#include "src/materials/RCSectionBuilder.hh"
#include "src/materials/RCSectionLayout.hh"
#include "src/validation/ReducedRCColumnReferenceSpec.hh"

// Passes when |a - b| <= tol and prints both values on failure.
#define CHECK_WITHIN(a, b, tol)                                                   \
    do {                                                                          \
        const double within_a_ = (a);                                             \
        const double within_b_ = (b);                                             \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol)); \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                          \
    } while (false)

namespace {

[[nodiscard]] fall_n::rc::RCColumnSpec make_spec()
{
    return {
        .b = 0.25,
        .h = 0.25,
        .cover = 0.03,
        .bar_diameter = 0.016,
        .tie_spacing = 0.08,
        .fpc = 30.0,
        .nu = 0.20,
        .steel_E = 200000.0,
        .steel_fy = 420.0,
        .steel_b = 0.01,
        .tie_fy = 420.0,
        .rho_s = 0.015,
        .kappa_y = 5.0 / 6.0,
        .kappa_z = 5.0 / 6.0,
    };
}

} // namespace

TEST_CASE("layout count and area partition")
{
    const auto spec = make_spec();
    const auto layout = fall_n::rc::build_rc_column_fiber_layout(spec);

    CHECK(layout.size() == fall_n::rc::canonical_rc_column_fiber_count());

    double concrete_area = 0.0;
    double steel_area = 0.0;
    std::size_t steel_count = 0;
    for (const auto& fiber : layout) {
        if (fiber.material_role ==
            fall_n::rc::RCSectionMaterialRole::reinforcing_steel) {
            steel_area += fiber.area;
            ++steel_count;
        } else {
            concrete_area += fiber.area;
        }
    }

    CHECK(steel_count == 8);
    CHECK_WITHIN(concrete_area, spec.b * spec.h, 1e-14);
    CHECK_WITHIN(
        steel_area,
        8.0 * fall_n::rc::rc_column_longitudinal_bar_area(spec),
        1e-14);
}

TEST_CASE("reference steel area summary matches the layout")
{
    const auto spec = make_spec();
    const auto reference = fall_n::rc::describe_reduced_rc_column_structural_steel_area(
            fall_n::rc::ReducedRCColumnReferenceSpec{
                .section_b_m = spec.b,
                .section_h_m = spec.h,
                .cover_m = spec.cover,
                .longitudinal_bar_diameter_m = spec.bar_diameter,
                .tie_spacing_m = spec.tie_spacing,
                .concrete_fpc_mpa = spec.fpc,
                .concrete_nu = spec.nu,
                .steel_E_mpa = spec.steel_E,
                .steel_fy_mpa = spec.steel_fy,
                .steel_b = spec.steel_b,
                .tie_fy_mpa = spec.tie_fy,
                .rho_s = spec.rho_s,
                .kappa_y = spec.kappa_y,
                .kappa_z = spec.kappa_z,
            });

    CHECK(reference.longitudinal_bar_count == 8);
    CHECK_WITHIN(
        reference.single_bar_area_m2,
        fall_n::rc::rc_column_longitudinal_bar_area(spec),
        1e-14);
    CHECK_WITHIN(
        reference.total_longitudinal_steel_area_m2,
        8.0 * fall_n::rc::rc_column_longitudinal_bar_area(spec),
        1e-14);
    CHECK_WITHIN(reference.gross_section_area_m2, spec.b * spec.h, 1e-14);
    CHECK_WITHIN(
        reference.longitudinal_steel_ratio,
        reference.total_longitudinal_steel_area_m2 /
            reference.gross_section_area_m2,
        1e-14);
}

TEST_CASE("layout is symmetric about the centroid")
{
    const auto spec = make_spec();
    const auto layout = fall_n::rc::build_rc_column_fiber_layout(spec);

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
    const auto layout = fall_n::rc::build_rc_column_fiber_layout(spec);
    const auto fibers = fall_n::rc::build_rc_column_fibers(
        spec,
        [] { return fall_n::rc::make_elastic_uniaxial_material(1.0); },
        [] { return fall_n::rc::make_elastic_uniaxial_material(2.0); },
        [] { return fall_n::rc::make_elastic_uniaxial_material(3.0); });

    REQUIRE(layout.size() == fibers.size());

    auto canonical = std::vector<std::tuple<double, double, double>>{};
    auto built = std::vector<std::tuple<double, double, double>>{};
    canonical.reserve(layout.size());
    built.reserve(fibers.size());

    for (const auto& fiber : layout) {
        canonical.emplace_back(fiber.y, fiber.z, fiber.area);
    }
    for (const auto& fiber : fibers) {
        built.emplace_back(fiber.y, fiber.z, fiber.A);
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
    const auto patches = fall_n::rc::rc_column_patch_layout(spec);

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
    fall_n::rc::RCBeamSpec spec{};
    spec.b = 0.30;
    spec.h = 0.60;
    spec.cover = 0.04;
    spec.bar_diameter = 0.016;
    const auto bars = fall_n::rc::rc_beam_longitudinal_bar_layout(spec);

    REQUIRE(bars.size() == 6);
    int top = 0;
    int bottom = 0;
    double sum_y = 0.0;
    double sum_z = 0.0;
    for (const auto& [y, z] : bars) {
        if (std::abs(z - 0.26) < 1e-14) { ++top; }
        if (std::abs(z + 0.26) < 1e-14) { ++bottom; }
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
    const auto reference_bars =
        fall_n::rc::rc_column_longitudinal_bar_positions(reference_spec);
    const auto reference_bar_area =
        fall_n::rc::rc_column_longitudinal_bar_area(reference_spec);

    const auto meshes = std::array{
        fall_n::rc::coarse_rc_column_section_mesh(),
        fall_n::rc::canonical_rc_column_section_mesh(),
        fall_n::rc::fine_rc_column_section_mesh(),
        fall_n::rc::ultra_fine_rc_column_section_mesh(),
    };

    for (const auto& mesh : meshes) {
        auto spec = reference_spec;
        spec.section_mesh = mesh;
        const auto layout = fall_n::rc::build_rc_column_fiber_layout(spec);

        CHECK(layout.size() == fall_n::rc::rc_column_fiber_count(spec));

        double concrete_area = 0.0;
        double steel_area = 0.0;
        double first_moment_y = 0.0;
        double first_moment_z = 0.0;
        auto bars = std::vector<std::tuple<double, double, double>>{};
        for (const auto& fiber : layout) {
            first_moment_y += fiber.area * fiber.y;
            first_moment_z += fiber.area * fiber.z;
            if (fiber.material_role ==
                fall_n::rc::RCSectionMaterialRole::reinforcing_steel) {
                steel_area += fiber.area;
                bars.emplace_back(fiber.y, fiber.z, fiber.area);
            } else {
                concrete_area += fiber.area;
            }
        }

        REQUIRE(bars.size() == reference_bars.size());
        CHECK_WITHIN(concrete_area, spec.b * spec.h, 1e-14);
        CHECK_WITHIN(steel_area, 8.0 * reference_bar_area, 1e-14);
        CHECK_WITHIN(first_moment_y, 0.0, 1e-14);
        CHECK_WITHIN(first_moment_z, 0.0, 1e-14);

        auto expected_bars = std::vector<std::tuple<double, double, double>>{};
        expected_bars.reserve(reference_bars.size());
        for (const auto& [y, z] : reference_bars) {
            expected_bars.emplace_back(y, z, reference_bar_area);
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
