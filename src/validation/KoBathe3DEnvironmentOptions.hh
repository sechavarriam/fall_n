#ifndef FALL_N_SRC_VALIDATION_KOBATHE3D_ENVIRONMENT_OPTIONS_HH
#define FALL_N_SRC_VALIDATION_KOBATHE3D_ENVIRONMENT_OPTIONS_HH

// =============================================================================
//  kobathe3d_options_from_environment — campaign-side reader of the former
//  KoBatheConcrete3D environment switches
// =============================================================================
//
//  The library no longer reads the environment (C6 step 3, defect R01).
//  Drivers and campaign code still launched with KOBATHE_ANCHOR_CAP_RATIO,
//  KOBATHE_CLOSURE_STIFF_FRAC or KOBATHE_VISCOUS_RATCHET_BETA read them here
//  and pass the result to KoBatheConcrete3D or to its factories.  Parsing
//  matches the removed library code.  An unset or empty variable keeps the
//  default, any other value goes through std::atof, and the constructor
//  clamps the ratchet factor to [0, 1].  The library itself must not include
//  this file.

#include <cstdlib>

#include "src/materials/constitutive_models/non_lineal/KoBatheConcrete3D.hh"

namespace fall_n {

[[nodiscard]] inline mat::KoBathe3DOptions
kobathe3d_options_from_environment(mat::KoBathe3DOptions options = {})
{
    const auto read = [](const char* name, double fallback) {
        const char* v = std::getenv(name);
        return (v != nullptr && v[0] != '\0') ? std::atof(v) : fallback;
    };
    options.anchor_cap_ratio =
        read("KOBATHE_ANCHOR_CAP_RATIO", options.anchor_cap_ratio);
    options.closure_stiffness_fraction =
        read("KOBATHE_CLOSURE_STIFF_FRAC", options.closure_stiffness_fraction);
    options.viscous_ratchet_beta =
        read("KOBATHE_VISCOUS_RATCHET_BETA", options.viscous_ratchet_beta);
    return options;
}

} // namespace fall_n

#endif // FALL_N_SRC_VALIDATION_KOBATHE3D_ENVIRONMENT_OPTIONS_HH
