#ifndef FALL_N_REDUCED_RC_COLUMN_SPECIMEN_PRESETS_HH
#define FALL_N_REDUCED_RC_COLUMN_SPECIMEN_PRESETS_HH

// =============================================================================
//  ReducedRCColumnSpecimenPresets.hh
// =============================================================================
//
//  Named specimen presets for the reduced RC column drivers.
//
//  `thesis_reference` reproduces the canonical reboot column bit-for-bit
//  (it returns default_reduced_rc_column_reference_spec_v). The PEER presets
//  encode the flexure-dominated cyclic column tests selected for the F1
//  experimental-validation campaign (CAMP-F1.1), with the values frozen in
//  papers/f1-conjugate-downscaling/campaigns/camp-f1.1-manifest.md:
//
//    - tanaka90_unit6 : Tanaka & Park (1990) Unit 6, PEER-SPD id 23
//    - tanaka90_unit7 : Tanaka & Park (1990) Unit 7, PEER-SPD id 24
//    - saatcioglu89_u6: Saatcioglu & Ozcebe (1989) U6, PEER-SPD id 107
//
//  Frozen calibration decisions (declared in the F1 manuscript): mill
//  certificate f_y (511 MPa for the Tanaka units), E_s = 200 GPa and
//  hardening ratio b = 0.01 carried over from the thesis specimen.
//
// =============================================================================

#include "ReducedRCColumnReferenceSpec.hh"

#include <stdexcept>
#include <string>
#include <string_view>

namespace fall_n::validation_reboot {

enum class ReducedRCColumnSpecimenPreset {
    thesis_reference,
    tanaka90_unit6,
    tanaka90_unit7,
    saatcioglu89_u6,
};

[[nodiscard]] constexpr std::string_view
to_string(ReducedRCColumnSpecimenPreset preset) noexcept
{
    switch (preset) {
        case ReducedRCColumnSpecimenPreset::thesis_reference:
            return "thesis_reference";
        case ReducedRCColumnSpecimenPreset::tanaka90_unit6:
            return "tanaka90_unit6";
        case ReducedRCColumnSpecimenPreset::tanaka90_unit7:
            return "tanaka90_unit7";
        case ReducedRCColumnSpecimenPreset::saatcioglu89_u6:
            return "saatcioglu89_u6";
    }
    return "unknown_specimen_preset";
}

[[nodiscard]] inline ReducedRCColumnSpecimenPreset
parse_reduced_rc_column_specimen_preset(const std::string& value)
{
    if (value == "thesis" || value == "thesis-reference" ||
        value == "thesis_reference") {
        return ReducedRCColumnSpecimenPreset::thesis_reference;
    }
    if (value == "tana90u6" || value == "tanaka90-unit6" ||
        value == "tanaka90_unit6") {
        return ReducedRCColumnSpecimenPreset::tanaka90_unit6;
    }
    if (value == "tana90u7" || value == "tanaka90-unit7" ||
        value == "tanaka90_unit7") {
        return ReducedRCColumnSpecimenPreset::tanaka90_unit7;
    }
    if (value == "saatu6" || value == "saatcioglu89-u6" ||
        value == "saatcioglu89_u6") {
        return ReducedRCColumnSpecimenPreset::saatcioglu89_u6;
    }
    throw std::invalid_argument(
        "Unsupported --specimen value (expected "
        "thesis|tana90u6|tana90u7|saatu6).");
}

[[nodiscard]] inline rc::ReducedRCColumnReferenceSpec
make_reduced_rc_column_reference_spec(ReducedRCColumnSpecimenPreset preset)
{
    auto spec = rc::default_reduced_rc_column_reference_spec_v;
    switch (preset) {
        case ReducedRCColumnSpecimenPreset::thesis_reference:
            return spec;
        case ReducedRCColumnSpecimenPreset::tanaka90_unit6:
            spec.column_height_m = 1.65;
            spec.section_b_m = 0.55;
            spec.section_h_m = 0.55;
            spec.cover_m = 0.04;
            spec.longitudinal_bar_diameter_m = 0.020;
            spec.longitudinal_bar_count = 12;
            spec.tie_spacing_m = 0.110;
            spec.concrete_fpc_mpa = 32.0;
            spec.steel_fy_mpa = 511.0;
            spec.tie_fy_mpa = 325.0;
            spec.rho_s = 0.017;
            return spec;
        case ReducedRCColumnSpecimenPreset::tanaka90_unit7:
            spec.column_height_m = 1.65;
            spec.section_b_m = 0.55;
            spec.section_h_m = 0.55;
            spec.cover_m = 0.04;
            spec.longitudinal_bar_diameter_m = 0.020;
            spec.longitudinal_bar_count = 12;
            spec.tie_spacing_m = 0.090;
            spec.concrete_fpc_mpa = 32.1;
            spec.steel_fy_mpa = 511.0;
            spec.tie_fy_mpa = 325.0;
            spec.rho_s = 0.021;
            return spec;
        case ReducedRCColumnSpecimenPreset::saatcioglu89_u6:
            spec.column_height_m = 1.00;
            spec.section_b_m = 0.35;
            spec.section_h_m = 0.35;
            spec.cover_m = 0.026;
            spec.longitudinal_bar_diameter_m = 0.025;
            spec.longitudinal_bar_count = 8;
            spec.tie_spacing_m = 0.065;
            spec.concrete_fpc_mpa = 37.3;
            spec.steel_fy_mpa = 437.0;
            spec.tie_fy_mpa = 425.0;
            spec.rho_s = 0.020;
            return spec;
    }
    throw std::invalid_argument("Unknown specimen preset.");
}

//  Constant axial load of the test, MN. The CLI value still wins when given.
[[nodiscard]] constexpr double
default_axial_compression_mn(ReducedRCColumnSpecimenPreset preset) noexcept
{
    switch (preset) {
        case ReducedRCColumnSpecimenPreset::thesis_reference:
            return 0.02;
        case ReducedRCColumnSpecimenPreset::tanaka90_unit6:
            return 0.968;
        case ReducedRCColumnSpecimenPreset::tanaka90_unit7:
            return 2.913;
        case ReducedRCColumnSpecimenPreset::saatcioglu89_u6:
            return 0.600;
    }
    return 0.0;
}

} // namespace fall_n::validation_reboot

#endif // FALL_N_REDUCED_RC_COLUMN_SPECIMEN_PRESETS_HH
