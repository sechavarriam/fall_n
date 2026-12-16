#pragma once

#include <fall_n/rc/SectionProperties.hh>
#include <fall_n/util/Label.hh>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace fall_n::rc {

struct FiberGrid {
    int cover_top_bottom_ny{8};
    int cover_top_bottom_nz{2};
    int cover_side_ny{2};
    int cover_side_nz{4};
    int core_ny{6};
    int core_nz{6};
};

[[nodiscard]] constexpr FiberGrid
coarse_rc_column_section_mesh() noexcept
{
    return {
        .cover_top_bottom_ny = 4,
        .cover_top_bottom_nz = 1,
        .cover_side_ny = 1,
        .cover_side_nz = 2,
        .core_ny = 3,
        .core_nz = 3,
    };
}

[[nodiscard]] constexpr FiberGrid
canonical_rc_column_section_mesh() noexcept
{
    return {};
}

[[nodiscard]] constexpr FiberGrid
fine_rc_column_section_mesh() noexcept
{
    return {
        .cover_top_bottom_ny = 16,
        .cover_top_bottom_nz = 4,
        .cover_side_ny = 4,
        .cover_side_nz = 8,
        .core_ny = 12,
        .core_nz = 12,
    };
}

[[nodiscard]] constexpr FiberGrid
ultra_fine_rc_column_section_mesh() noexcept
{
    return {
        .cover_top_bottom_ny = 24,
        .cover_top_bottom_nz = 6,
        .cover_side_ny = 6,
        .cover_side_nz = 12,
        .core_ny = 18,
        .core_nz = 18,
    };
}

[[nodiscard]] constexpr bool
is_valid_rc_column_section_mesh(const FiberGrid& mesh) noexcept
{
    return mesh.cover_top_bottom_ny > 0 &&
           mesh.cover_top_bottom_nz > 0 &&
           mesh.cover_side_ny > 0 &&
           mesh.cover_side_nz > 0 &&
           mesh.core_ny > 0 &&
           mesh.core_nz > 0;
}

struct ColumnSpec {
    double b;
    double h;
    double cover;
    double bar_diameter;
    //  Longitudinal bar count. 8 keeps the canonical corner+midside pattern;
    //  12 places four bars per face (Tanaka-Park PEER specimens).
    int num_bars = 8;
    double tie_spacing;

    double fpc;
    double nu;
    double concrete_ft_ratio = 0.10;
    double concrete_tension_softening_multiplier = 0.0;
    double concrete_tension_residual_tangent_ratio = 1.0e-6;
    double concrete_tension_transition_multiplier = 0.0;

    double steel_E;
    double steel_fy;
    double steel_b;

    double tie_fy;
    double rho_s = 0.015;

    double ky = 5.0 / 6.0;
    double kz = 5.0 / 6.0;

    FiberGrid grid{};
};

enum class Zone {
    cover_top,
    cover_bottom,
    cover_left,
    cover_right,
    core,
    bars,
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<Zone>, 6> labels(Zone) noexcept
{
    using enum Zone;
    return {{{cover_top, "cover_top"},
             {cover_bottom, "cover_bottom"},
             {cover_left, "cover_left"},
             {cover_right, "cover_right"},
             {core, "confined_core"},
             {bars, "longitudinal_steel"}}};
}
static_assert(fall_n::util::is_complete(labels(Zone{})));

[[nodiscard]] constexpr std::string_view to_string(Zone zone) noexcept
{
    return fall_n::util::to_string(zone);
}

enum class RCSectionMaterialRole {
    unconfined_concrete,
    confined_concrete,
    reinforcing_steel,
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<RCSectionMaterialRole>, 3> labels(RCSectionMaterialRole) noexcept
{
    using enum RCSectionMaterialRole;
    return {{{unconfined_concrete, "unconfined_concrete"},
             {confined_concrete, "confined_concrete"},
             {reinforcing_steel, "reinforcing_steel"}}};
}
static_assert(fall_n::util::is_complete(labels(RCSectionMaterialRole{})));

[[nodiscard]] constexpr std::string_view to_string(RCSectionMaterialRole role) noexcept
{
    return fall_n::util::to_string(role);
}

struct Patch {
    double y_min;
    double y_max;
    int ny;
    double z_min;
    double z_max;
    int nz;
    Zone zone;
    RCSectionMaterialRole role;
};

struct FiberRecord {
    std::size_t id;
    double y;
    double z;
    double area;
    Zone zone;
    RCSectionMaterialRole role;
};

/// Concrete patches of a rectangular RC section: four cover patches and the
/// confined core, whose boundary lies `cover` inside each face (the same
/// distance places the bar centres). The patches cover the full b × h: the
/// area displaced by the bars is not deducted, so the elastic section is
/// b h + n A_s rather than the textbook b h + (n − 1) A_s.
[[nodiscard]] inline auto
make_patches(const ColumnSpec& s)
{
    if (!is_valid_rc_column_section_mesh(s.grid)) {
        throw std::invalid_argument(
            "RC column section mesh requires strictly positive subdivisions.");
    }

    const double y_edge = 0.5 * s.b;
    const double z_edge = 0.5 * s.h;
    const double y_core = y_edge - s.cover;
    const double z_core = z_edge - s.cover;

    return std::array<Patch, 5>{{
        {
            .y_min = -y_edge,
            .y_max = y_edge,
            .ny = s.grid.cover_top_bottom_ny,
            .z_min = -z_edge,
            .z_max = -z_core,
            .nz = s.grid.cover_top_bottom_nz,
            .zone = Zone::cover_bottom,
            .role = RCSectionMaterialRole::unconfined_concrete,
        },
        {
            .y_min = -y_edge,
            .y_max = y_edge,
            .ny = s.grid.cover_top_bottom_ny,
            .z_min = z_core,
            .z_max = z_edge,
            .nz = s.grid.cover_top_bottom_nz,
            .zone = Zone::cover_top,
            .role = RCSectionMaterialRole::unconfined_concrete,
        },
        {
            .y_min = -y_edge,
            .y_max = -y_core,
            .ny = s.grid.cover_side_ny,
            .z_min = -z_core,
            .z_max = z_core,
            .nz = s.grid.cover_side_nz,
            .zone = Zone::cover_left,
            .role = RCSectionMaterialRole::unconfined_concrete,
        },
        {
            .y_min = y_core,
            .y_max = y_edge,
            .ny = s.grid.cover_side_ny,
            .z_min = -z_core,
            .z_max = z_core,
            .nz = s.grid.cover_side_nz,
            .zone = Zone::cover_right,
            .role = RCSectionMaterialRole::unconfined_concrete,
        },
        {
            .y_min = -y_core,
            .y_max = y_core,
            .ny = s.grid.core_ny,
            .z_min = -z_core,
            .z_max = z_core,
            .nz = s.grid.core_nz,
            .zone = Zone::core,
            .role = RCSectionMaterialRole::confined_concrete,
        },
    }};
}

[[nodiscard]] constexpr auto
rc_column_longitudinal_bar_positions(const ColumnSpec& s) noexcept
{
    const double y_bar = 0.5 * s.b - s.cover;
    const double z_bar = 0.5 * s.h - s.cover;

    return std::array<std::pair<double, double>, 8>{{
        {-y_bar, -z_bar}, { y_bar, -z_bar},
        {-y_bar,  z_bar}, { y_bar,  z_bar},
        { 0.0,   -z_bar}, { 0.0,    z_bar},
        {-y_bar,  0.0  }, { y_bar,   0.0  },
    }};
}

[[nodiscard]] constexpr double
bar_area(const ColumnSpec& s) noexcept
{
    return bar_area(s.bar_diameter);
}

//  Count-aware bar layout. The 8-bar branch reproduces the canonical
//  pattern above exactly; the 12-bar branch places four bars per face
//  (shared corners, intermediates at the thirds of the core width), the
//  arrangement of the Tanaka-Park PEER specimens.
[[nodiscard]] inline std::vector<std::pair<double, double>>
place_bars(const ColumnSpec& s)
{
    const double y_bar = 0.5 * s.b - s.cover;
    const double z_bar = 0.5 * s.h - s.cover;

    if (s.num_bars == 8) {
        const auto canonical = rc_column_longitudinal_bar_positions(s);
        return {canonical.begin(), canonical.end()};
    }
    if (s.num_bars == 12) {
        const double y_mid = y_bar / 3.0;
        const double z_mid = z_bar / 3.0;
        return {
            {-y_bar, -z_bar}, { y_bar, -z_bar},
            {-y_bar,  z_bar}, { y_bar,  z_bar},
            {-y_mid, -z_bar}, { y_mid, -z_bar},
            {-y_mid,  z_bar}, { y_mid,  z_bar},
            {-y_bar, -z_mid}, {-y_bar,  z_mid},
            { y_bar, -z_mid}, { y_bar,  z_mid},
        };
    }
    throw std::invalid_argument(
        "RC column longitudinal bar layout supports 8 or 12 bars.");
}

[[nodiscard]] constexpr std::size_t
canonical_rc_column_fiber_count() noexcept
{
    return 92;
}

[[nodiscard]] constexpr std::size_t
rc_column_concrete_fiber_count(const FiberGrid& mesh) noexcept
{
    return 2u * static_cast<std::size_t>(
                    mesh.cover_top_bottom_ny * mesh.cover_top_bottom_nz) +
           2u * static_cast<std::size_t>(
                    mesh.cover_side_ny * mesh.cover_side_nz) +
           static_cast<std::size_t>(mesh.core_ny * mesh.core_nz);
}

[[nodiscard]] constexpr std::size_t
num_fibers(const ColumnSpec& s) noexcept
{
    return rc_column_concrete_fiber_count(s.grid) +
           static_cast<std::size_t>(s.num_bars);
}

[[nodiscard]] inline std::vector<FiberRecord>
place_fibers(const ColumnSpec& s)
{
    const auto patches = make_patches(s);
    const auto bars = place_bars(s);
    const auto area_bar = bar_area(s);

    std::vector<FiberRecord> layout;
    layout.reserve(num_fibers(s));

    const auto append_patch = [&](const Patch& patch) {
        const double dy =
            (patch.y_max - patch.y_min) / static_cast<double>(patch.ny);
        const double dz =
            (patch.z_max - patch.z_min) / static_cast<double>(patch.nz);
        const double area = dy * dz;

        for (int iy = 0; iy < patch.ny; ++iy) {
            for (int iz = 0; iz < patch.nz; ++iz) {
                layout.push_back({
                    .id = layout.size(),
                    .y = patch.y_min + (static_cast<double>(iy) + 0.5) * dy,
                    .z = patch.z_min + (static_cast<double>(iz) + 0.5) * dz,
                    .area = area,
                    .zone = patch.zone,
                    .role = patch.role,
                });
            }
        }
    };

    for (const auto& patch : patches) {
        append_patch(patch);
    }

    for (const auto& [y, z] : bars) {
        layout.push_back({
            .id = layout.size(),
            .y = y,
            .z = z,
            .area = area_bar,
            .zone = Zone::bars,
            .role = RCSectionMaterialRole::reinforcing_steel,
        });
    }

    return layout;
}

}  // namespace fall_n::rc

// =============================================================================
//  ReducedRCColumnReferenceSpec.hh
// =============================================================================
//
//  Canonical geometric / material specification for the reduced reinforced-
//  concrete column reboot.
//
//  This header exists to decouple the new validation reboot from the older
//  table-cyclic support constants. The rebooted reduced-column campaign should
//  be able to reference one normative section/column definition without pulling
//  legacy driver support surfaces into every new artifact.
//
// =============================================================================

namespace fall_n::rc {

struct ReducedRCColumnReferenceSpec {
    double height{3.2};
    double section_b_m{0.25};
    double section_h_m{0.25};
    double cover_m{0.03};
    double longitudinal_bar_diameter_m{0.016};
    int num_bars{8};
    double tie_spacing_m{0.08};

    double concrete_fpc_mpa{30.0};
    double concrete_nu{0.20};
    double concrete_ft_ratio{0.02};
    double concrete_tension_softening_multiplier{0.50};
    double concrete_tension_residual_tangent_ratio{1.0e-6};
    double concrete_tension_transition_multiplier{0.50};

    double steel_E_mpa{200000.0};
    double steel_fy_mpa{420.0};
    double steel_b{0.01};

    double tie_fy_mpa{420.0};
    double rho_s{0.015};

    double ky{5.0 / 6.0};
    double kz{5.0 / 6.0};

    FiberGrid grid{};
};

inline constexpr ReducedRCColumnReferenceSpec
reference_column{};

struct SteelArea {
    std::size_t num_bars{0};
    double bar{0.0};
    double total{0.0};
    double gross{0.0};
    double ratio{0.0};
};

[[nodiscard]] constexpr ColumnSpec
to_rc_column_section_spec(const ReducedRCColumnReferenceSpec& spec) noexcept
{
    return ColumnSpec{
        .b = spec.section_b_m,
        .h = spec.section_h_m,
        .cover = spec.cover_m,
        .bar_diameter = spec.longitudinal_bar_diameter_m,
        .num_bars = spec.num_bars,
        .tie_spacing = spec.tie_spacing_m,
        .fpc = spec.concrete_fpc_mpa,
        .nu = spec.concrete_nu,
        .concrete_ft_ratio = spec.concrete_ft_ratio,
        .concrete_tension_softening_multiplier =
            spec.concrete_tension_softening_multiplier,
        .concrete_tension_residual_tangent_ratio =
            spec.concrete_tension_residual_tangent_ratio,
        .concrete_tension_transition_multiplier =
            spec.concrete_tension_transition_multiplier,
        .steel_E = spec.steel_E_mpa,
        .steel_fy = spec.steel_fy_mpa,
        .steel_b = spec.steel_b,
        .tie_fy = spec.tie_fy_mpa,
        .rho_s = spec.rho_s,
        .ky = spec.ky,
        .kz = spec.kz,
        .grid = spec.grid,
    };
}

[[nodiscard]] inline SteelArea
steel_area(
    const ReducedRCColumnReferenceSpec& spec =
        reference_column)
{
    const auto section_spec = to_rc_column_section_spec(spec);
    const auto positions = place_bars(section_spec);
    const double single_bar_area =
        bar_area(section_spec);
    const double total_steel_area =
        static_cast<double>(positions.size()) * single_bar_area;
    const double gross_area = spec.section_b_m * spec.section_h_m;

    return {
        .num_bars = positions.size(),
        .bar = single_bar_area,
        .total = total_steel_area,
        .gross = gross_area,
        .ratio =
            gross_area > 0.0 ? total_steel_area / gross_area : 0.0,
    };
}

}  // namespace fall_n::rc
