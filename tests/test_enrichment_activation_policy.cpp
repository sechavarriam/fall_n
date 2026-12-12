// Tests the gates that decide when a local site activates XFEM enrichment.

#include "doctest.h"

#include "src/reconstruction/EnrichmentActivationPolicy.hh"

using namespace fall_n;

TEST_CASE("default activation thresholds") {
    EnrichmentActivationThresholds th{};
    CHECK(th.damage_threshold == 0.20);
    CHECK(th.activation_macro_step == 10);
}

TEST_CASE("a continuum smeared site is never a candidate") {
    // Rejected even with high damage.
    EnrichmentActivationThresholds th{};
    EnrichmentActivationProbe p{
        .site_kind = LocalModelKind::continuum_smeared,
        .damage_index = 0.95,
        .principal_strain_magnitude = 1.0e-2,
        .macro_load_step = 50};
    CHECK(!should_activate_enrichment(p, th));
    CHECK(classify_enrichment_activation(p, th) ==
          EnrichmentActivationReason::rejected_unsupported_site_kind);
}

TEST_CASE("an XFEM site before the activation step is rejected") {
    EnrichmentActivationThresholds th{};
    EnrichmentActivationProbe p{
        .site_kind = LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.5,
        .principal_strain_magnitude = 1.0e-2,
        .macro_load_step = 5};
    CHECK(!should_activate_enrichment(p, th));
    CHECK(classify_enrichment_activation(p, th) ==
          EnrichmentActivationReason::rejected_below_macro_step_gate);
}

TEST_CASE("an undamaged XFEM site is rejected") {
    EnrichmentActivationThresholds th{};
    EnrichmentActivationProbe p{
        .site_kind = LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.05,
        .principal_strain_magnitude = 1.0e-2,
        .macro_load_step = 20};
    CHECK(!should_activate_enrichment(p, th));
    CHECK(classify_enrichment_activation(p, th) ==
          EnrichmentActivationReason::rejected_below_damage_threshold);
}

TEST_CASE("a damaged XFEM site with a small principal strain is rejected") {
    EnrichmentActivationThresholds th{};
    EnrichmentActivationProbe p{
        .site_kind = LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.5,
        .principal_strain_magnitude = 1.0e-4,
        .macro_load_step = 20};
    CHECK(!should_activate_enrichment(p, th));
    CHECK(classify_enrichment_activation(p, th) ==
          EnrichmentActivationReason::
              rejected_below_principal_strain_threshold);
}

TEST_CASE("a site that passes every gate is activated") {
    EnrichmentActivationThresholds th{};
    EnrichmentActivationProbe p{
        .site_kind = LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.30,
        .principal_strain_magnitude = 5.0e-3,
        .macro_load_step = 12};
    CHECK(should_activate_enrichment(p, th));
    CHECK(classify_enrichment_activation(p, th) ==
          EnrichmentActivationReason::activated);
}

TEST_CASE("values equal to the thresholds pass the gates") {
    EnrichmentActivationThresholds th{};
    EnrichmentActivationProbe p{
        .site_kind = LocalModelKind::xfem_shifted_heaviside,
        .damage_index = th.damage_threshold,
        .principal_strain_magnitude = th.principal_strain_threshold,
        .macro_load_step = th.activation_macro_step};
    CHECK(should_activate_enrichment(p, th));
}

TEST_CASE("permissive thresholds activate a probe the defaults reject") {
    EnrichmentActivationProbe p{
        .site_kind = LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.10,
        .principal_strain_magnitude = 1.0e-3,
        .macro_load_step = 5};
    CHECK(!should_activate_enrichment(p));
    EnrichmentActivationThresholds permissive{
        .damage_threshold = 0.05,
        .principal_strain_threshold = 5.0e-4,
        .activation_macro_step = 0};
    CHECK(should_activate_enrichment(p, permissive));
}
