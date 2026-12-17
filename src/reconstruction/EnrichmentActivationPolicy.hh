#ifndef FALL_N_SRC_RECONSTRUCTION_ENRICHMENT_ACTIVATION_POLICY_HH
#define FALL_N_SRC_RECONSTRUCTION_ENRICHMENT_ACTIVATION_POLICY_HH

// Adaptive enrichment activation policy.
//
// Pure header, dependency-free predicate consumed by the multiscale
// orchestrator before promoting a continuum-smeared local site to an
// XFEM-enriched site. The predicate is a small piece of data + logic
// that both `LocalContinuumEvolver` and `LocalXFEMEvolver` can share
// without dragging in the macro / micro solver headers.
//
// Decision rule (canonical):
//   activate_enrichment ⇔
//       site_kind ∈ {xfem_shifted_heaviside}                            (gate)
//       AND damage_index               >= damage_threshold              (kinematic)
//       AND principal_strain_magnitude >= principal_strain_threshold    (kinematic)
//       AND macro_load_step            >= activation_macro_step         (guarded)
//
// Defaults match the value used in the 200 mm canonical run (NZ=4
// shifted-Heaviside, bounded dowel-x bridging) and the guarded coupling
// activation step (10) used in the guarded FE2 runs.

#include <string_view>

#include "src/reconstruction/LocalModelKind.hh"

namespace fall_n::fe2 {

struct EnrichmentOptions {
    /// Scalar damage index in [0, 1]; site activates above this.
    double min_damage{0.20};
    /// Principal strain magnitude (absolute, dimensionless) above which
    /// strain localisation is considered onset.
    double min_strain{2.5e-3};
    /// First macro step in which guarded activation is admissible.
    /// Mirrors `MultiscaleAnalysis::set_coupling_start_step()`.
    int first_step{10};
};

struct SiteIndicators {
    LocalKind kind{LocalKind::unspecified};
    double damage{0.0};
    double principal_strain{0.0};
    int macro_step{0};
};

[[nodiscard]] constexpr bool
can_enrich(const SiteIndicators& probe,
                           const EnrichmentOptions& th =
                               EnrichmentOptions{}) noexcept
{
    if (!is_enrichable(probe.kind)) {
        return false;
    }
    if (probe.macro_step < th.first_step) {
        return false;
    }
    if (probe.damage < th.min_damage) {
        return false;
    }
    if (probe.principal_strain < th.min_strain) {
        return false;
    }
    return true;
}

/// Reason code emitted by audit/diagnostics after a guarded check.
enum class Activation {
    activated,
    unsupported,
    early_step,
    low_damage,
    low_strain,
};

[[nodiscard]] constexpr Activation
check_activation(const SiteIndicators& probe,
                               const EnrichmentOptions& th =
                                   EnrichmentOptions{}) noexcept
{
    if (!is_enrichable(probe.kind)) {
        return Activation::unsupported;
    }
    if (probe.macro_step < th.first_step) {
        return Activation::early_step;
    }
    if (probe.damage < th.min_damage) {
        return Activation::low_damage;
    }
    if (probe.principal_strain < th.min_strain) {
        return Activation::low_strain;
    }
    return Activation::activated;
}

[[nodiscard]] constexpr std::string_view
to_string(Activation r) noexcept
{
    switch (r) {
        case Activation::activated:
            return "activated";
        case Activation::unsupported:
            return "rejected_unsupported_site_kind";
        case Activation::early_step:
            return "rejected_below_macro_step_gate";
        case Activation::low_damage:
            return "rejected_below_damage_threshold";
        case Activation::low_strain:
            return "rejected_below_principal_strain_threshold";
    }
    return "unknown";
}

}  // namespace fall_n::fe2

#endif  // FALL_N_SRC_RECONSTRUCTION_ENRICHMENT_ACTIVATION_POLICY_HH
