// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Gate that decides whether a two-scale site may switch its local model to XFEM enrichment:
/// the thresholds fe2::EnrichmentOptions, the site state fe2::SiteIndicators, the predicate
/// fe2::can_enrich and the outcome fe2::Activation with its labels. Header-only and free of
/// solver headers, so drivers and local models can share it. XFEM after [XFEM_Original_Moes1999].

#include <string_view>

#include <fall_n/fe2/LocalKind.hh>

namespace fall_n::fe2 {

/// Thresholds of the XFEM activation gate of a site.
///
/// A site may be enriched when all of these hold, in the order that check_activation tests
/// them:
///   is_enrichable(kind),  macro_step ≥ first_step,  damage ≥ min_damage,
///   principal_strain ≥ min_strain.
/// The defaults are screening values, not calibrated parameters: a damage of 0.20, a principal
/// strain of 2.5·10⁻³ (well past the cracking strain f_t/E_c ≈ 10⁻⁴ of a normal-strength
/// concrete) and macro step 10.
struct EnrichmentOptions {
    /// Smallest scalar damage of the site that admits activation [-], in [0, 1].
    double min_damage{0.20};
    /// Smallest principal strain magnitude of the site that admits activation [-].
    double min_strain{2.5e-3};
    /// First macro step at which activation is admissible [-]; the role of
    /// fe2::AnalysisOptions::start_step for the coupling.
    int first_step{10};
};

/// State of one site as the activation gate reads it.
///
/// The caller fills the measures; the gate does not compute them. A driver may pass a proxy,
/// for instance a strain built from a macro curvature and a length.
struct SiteIndicators {
    /// Kind of the local model of the site.
    LocalKind kind{LocalKind::unspecified};
    /// Scalar damage of the site [-], in [0, 1].
    double damage{0.0};
    /// Principal strain magnitude of the site [-].
    double principal_strain{0.0};
    /// Index of the current macro step [-].
    int macro_step{0};
};

/// Whether the site passes every test of the activation gate.
///
/// Equivalent to check_activation(indicators, th) == Activation::activated. Each comparison is
/// inclusive (≥).
///
/// \param indicators  state of the site
/// \param th          thresholds of the gate
/// \return true when the kind is enrichable and the step, damage and strain reach their
///         thresholds
[[nodiscard]] constexpr bool can_enrich(const SiteIndicators& indicators,
                                        const EnrichmentOptions& th = EnrichmentOptions{}) noexcept
{
    if (!is_enrichable(indicators.kind)) {
        return false;
    }
    if (indicators.macro_step < th.first_step) {
        return false;
    }
    if (indicators.damage < th.min_damage) {
        return false;
    }
    if (indicators.principal_strain < th.min_strain) {
        return false;
    }
    return true;
}

/// Outcome of the activation gate of a site: activation, or the first test that failed.
///
/// The labels of to_string(Activation) are an output schema.
enum class Activation {
    activated,   ///< every test passed; label "activated"
    unsupported, ///< the kind is not enrichable; label "rejected_unsupported_site_kind"
    early_step,  ///< macro_step < first_step; label "rejected_below_macro_step_gate"
    low_damage,  ///< damage < min_damage; label "rejected_below_damage_threshold"
    low_strain,  ///< principal_strain < min_strain; label
                 ///< "rejected_below_principal_strain_threshold"
};

/// Outcome of the activation gate of a site, with the first failing test.
///
/// The tests run in the order kind, macro step, damage, principal strain, and the first that
/// fails names the outcome.
///
/// \param indicators  state of the site
/// \param th          thresholds of the gate
/// \return Activation::activated, or the reason of the rejection
[[nodiscard]] constexpr Activation
check_activation(const SiteIndicators& indicators,
                 const EnrichmentOptions& th = EnrichmentOptions{}) noexcept
{
    if (!is_enrichable(indicators.kind)) {
        return Activation::unsupported;
    }
    if (indicators.macro_step < th.first_step) {
        return Activation::early_step;
    }
    if (indicators.damage < th.min_damage) {
        return Activation::low_damage;
    }
    if (indicators.principal_strain < th.min_strain) {
        return Activation::low_strain;
    }
    return Activation::activated;
}

/// Label of an Activation outcome, written to reports.
///
/// \param r  outcome of the gate
/// \return the label listed at each enumerator, or "unknown" for a value outside the enum
[[nodiscard]] constexpr std::string_view to_string(Activation r) noexcept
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

} // namespace fall_n::fe2
