#ifndef FALL_N_SRC_MATERIALS_MATERIAL_BRANCH_HH
#define FALL_N_SRC_MATERIALS_MATERIAL_BRANCH_HH

// =============================================================================
//  Branch and mode enums of constitutive laws seen by post-processing
// =============================================================================
//
//  InternalFieldSnapshot carries these values out of the constitutive laws,
//  so they live in a header without the laws themselves. Each enum has a
//  label table (utils/Label.hh) that gives the text written to output files.
//
// =============================================================================

#include <array>
#include <cstdint>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::mat {

// Branch of the Kent-Park uniaxial concrete law after the last commit.
//   virgin                     no strain committed yet
//   compression_envelope       new compressive minimum: on the envelope
//   compression_unload_reload  compressive strain above the minimum
//   tension                    positive strain: tension envelope or cracked
enum class KentParkBranch : std::uint8_t {
    virgin,
    compression_envelope,
    compression_unload_reload,
    tension
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<KentParkBranch>, 4>
labels(KentParkBranch) noexcept
{
    using enum KentParkBranch;
    return {{{virgin, "virgin"},
             {compression_envelope, "compression_envelope"},
             {compression_unload_reload, "compression_unload_reload"},
             {tension, "tension"}}};
}
static_assert(fall_n::util::is_complete(labels(KentParkBranch{})));

// Return-mapping path taken by the last Ko-Bathe 3D stress update.
enum class KoBathe3DSolutionMode {
    PredictorOnly,
    NoFlowTension,
    NoFlowCompressionUnloading,
    CompressiveFlow
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<KoBathe3DSolutionMode>, 4>
labels(KoBathe3DSolutionMode) noexcept
{
    using enum KoBathe3DSolutionMode;
    return {{{PredictorOnly, "predictor_only"},
             {NoFlowTension, "no_flow_tension"},
             {NoFlowCompressionUnloading, "no_flow_compression_unloading"},
             {CompressiveFlow, "compressive_flow"}}};
}
static_assert(fall_n::util::is_complete(labels(KoBathe3DSolutionMode{})));

// Meaning of the fracture history pair (sigma_o_max, tau_o_max) of a law.
//   octahedral_peak  Ko-Bathe laws: the most compressive octahedral normal
//                    stress and the largest octahedral shear stress reached
//   principal_peak   crack-band laws: the largest value reached by the
//                    tensile principal stress max(sigma_1, 0) and by the
//                    Tresca radius (sigma_1 - sigma_3) / 2
enum class FractureHistoryMeasure : std::uint8_t {
    octahedral_peak,
    principal_peak
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<FractureHistoryMeasure>, 2>
labels(FractureHistoryMeasure) noexcept
{
    using enum FractureHistoryMeasure;
    return {{{octahedral_peak, "octahedral_peak"},
             {principal_peak, "principal_peak"}}};
}
static_assert(fall_n::util::is_complete(labels(FractureHistoryMeasure{})));

}  // namespace fall_n::mat

#endif // FALL_N_SRC_MATERIALS_MATERIAL_BRANCH_HH
