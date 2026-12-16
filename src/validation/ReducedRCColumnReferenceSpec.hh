#ifndef FALL_N_REDUCED_RC_COLUMN_REFERENCE_SPEC_HH
#define FALL_N_REDUCED_RC_COLUMN_REFERENCE_SPEC_HH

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

#include "../materials/RCSectionBuilder.hh"

#include <cstddef>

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

[[nodiscard]] inline Material<mat::Timoshenko3D>
make_default_reduced_rc_column_section_material()
{
    return make_section(
        to_rc_column_section_spec(reference_column));
}

}  // namespace fall_n::rc

#endif // FALL_N_REDUCED_RC_COLUMN_REFERENCE_SPEC_HH
