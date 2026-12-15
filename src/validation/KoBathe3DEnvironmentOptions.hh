#ifndef FALL_N_SRC_VALIDATION_KOBATHE3D_ENVIRONMENT_OPTIONS_HH
#define FALL_N_SRC_VALIDATION_KOBATHE3D_ENVIRONMENT_OPTIONS_HH

// =============================================================================
//  kobathe3d_options_from_environment — campaign-side reader of the former
//  KoBatheConcrete3D environment switches
// =============================================================================
//
//  The library no longer reads the environment (C6 step 3, defect R01).
//  Drivers and campaign code still launched with KOBATHE_CLOSURE_STIFF_FRAC
//  or KOBATHE_VISCOUS_RATCHET_BETA read them here and pass the result to
//  KoBathe3D or to its factories.  KOBATHE_ANCHOR_CAP_RATIO steered a bridge
//  that the law no longer has, so any value but its default 1 stops.  Parsing
//  matches the removed library code.  An unset or empty variable keeps the
//  default, any other value goes through std::atof, and the constructor
//  clamps the ratchet factor to [0, 1].  The library itself must not include
//  this file.

#include <cstdlib>
#include <stdexcept>

#include <fall_n/mat/KoBathe3D.hh>

namespace fall_n {

[[nodiscard]] inline mat::KoBathe3DOptions
kobathe3d_options_from_environment(mat::KoBathe3DOptions options = {})
{
    const auto read = [](const char* name, double fallback) {
        const char* v = std::getenv(name);
        return (v != nullptr && v[0] != '\0') ? std::atof(v) : fallback;
    };
    if (read("KOBATHE_ANCHOR_CAP_RATIO", 1.0) != 1.0) {
        throw std::invalid_argument(
            "KOBATHE_ANCHOR_CAP_RATIO: the Ko-Bathe law anchors every crack at "
            "f_t at most; unset the variable");
    }
    options.closure_stiffness_fraction =
        read("KOBATHE_CLOSURE_STIFF_FRAC", options.closure_stiffness_fraction);
    options.viscous_ratchet_beta =
        read("KOBATHE_VISCOUS_RATCHET_BETA", options.viscous_ratchet_beta);
    return options;
}

} // namespace fall_n

#endif // FALL_N_SRC_VALIDATION_KOBATHE3D_ENVIRONMENT_OPTIONS_HH
