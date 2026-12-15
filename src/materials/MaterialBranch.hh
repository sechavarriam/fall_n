#ifndef FALL_N_SRC_MATERIALS_MATERIAL_BRANCH_HH
#define FALL_N_SRC_MATERIALS_MATERIAL_BRANCH_HH

/// \file
/// Branch and mode enumerations of constitutive laws that FieldSnapshot carries to
/// post-processing, kept apart from the laws so the snapshot does not include them:
/// KentParkBranch [KentPark1971_FlexuralMembersConfinedConcrete], KoBathe3DSolutionMode
/// [Ko-Bathe2026_NewConcreteMaterialModel] and PeakMeasure [BazantOh1983_CrackBandConcrete].
/// Each has a label table (fall_n/util/Label.hh) with the text written to output files.

#include <array>
#include <cstdint>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::mat {

/// Branch of the Kent–Park uniaxial concrete law after the last commit
/// [KentPark1971_FlexuralMembersConfinedConcrete].
enum class KentParkBranch : std::uint8_t {
    virgin,                     ///< no strain committed yet
    compression_envelope,       ///< a new most compressive strain: on the compression envelope
    compression_unload_reload,  ///< non-positive strain above the most compressive one
    tension                     ///< positive strain: on the tension envelope or cracked
};

/// Text of each KentParkBranch written to output files: the enumerator names.
///
/// A static assertion checks that the table covers every enumerator.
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

/// Path taken by the last stress update of the Ko–Bathe 3D law
/// [Ko-Bathe2026_NewConcreteMaterialModel].
///
/// The update computes the octahedral stresses σ_o and τ_o of the uncracked secant stress and
/// chooses the path from them; the tension and unloading paths are the no-flow updates.
enum class KoBathe3DSolutionMode {
    /// Elastic predictor only: the value before any update.
    predictor,
    /// No-flow update in a tensile state, σ_o ≥ 0.
    tension,
    /// No-flow update in compression without loading: σ_o < 0 and τ_o not above its
    /// committed peak.
    unloading,
    /// Compressive loading, σ_o < 0 and τ_o above its committed peak: the plastic
    /// correction runs.
    flow
};

/// Text of each KoBathe3DSolutionMode written to output files: predictor_only,
/// no_flow_tension, no_flow_compression_unloading and compressive_flow.
///
/// A static assertion checks that the table covers every enumerator.
[[nodiscard]] constexpr std::array<fall_n::util::Label<KoBathe3DSolutionMode>, 4>
labels(KoBathe3DSolutionMode) noexcept
{
    using enum KoBathe3DSolutionMode;
    return {{{predictor, "predictor_only"},
             {tension, "no_flow_tension"},
             {unloading, "no_flow_compression_unloading"},
             {flow, "compressive_flow"}}};
}
static_assert(fall_n::util::is_complete(labels(KoBathe3DSolutionMode{})));

/// Meaning of the fracturing history pair (FieldSnapshot::peak_normal,
/// FieldSnapshot::peak_shear) that a law exports.
enum class PeakMeasure : std::uint8_t {
    /// Ko–Bathe laws [Ko-Bathe2026_NewConcreteMaterialModel]: the most compressive octahedral
    /// normal stress σ_o and the largest octahedral shear stress τ_o reached.
    octahedral_peak,
    /// Crack-band laws [BazantOh1983_CrackBandConcrete] and the componentwise Kent–Park 3D
    /// law: the largest values reached by the tensile principal stress max(σ₁, 0) and by the
    /// Tresca radius (σ₁ − σ₃)/2, with σ₁ ≥ σ₂ ≥ σ₃ the principal stresses.
    principal_peak
};

/// Text of each PeakMeasure written to output files: the enumerator names.
///
/// A static assertion checks that the table covers every enumerator.
[[nodiscard]] constexpr std::array<fall_n::util::Label<PeakMeasure>, 2>
labels(PeakMeasure) noexcept
{
    using enum PeakMeasure;
    return {{{octahedral_peak, "octahedral_peak"},
             {principal_peak, "principal_peak"}}};
}
static_assert(fall_n::util::is_complete(labels(PeakMeasure{})));

}  // namespace fall_n::mat

#endif // FALL_N_SRC_MATERIALS_MATERIAL_BRANCH_HH
