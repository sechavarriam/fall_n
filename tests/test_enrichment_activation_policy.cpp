// Tests the gates that decide when a local site activates XFEM enrichment.

#include "doctest.h"

#include "src/reconstruction/EnrichmentActivationPolicy.hh"

using namespace fall_n;

TEST_CASE("default activation thresholds") {
    fe2::EnrichmentActivationThresholds th{};
    CHECK(th.damage_threshold == 0.20);
    CHECK(th.activation_macro_step == 10);
}

TEST_CASE("a continuum smeared site is never a candidate") {
    // Rejected even with high damage.
    fe2::EnrichmentActivationThresholds th{};
    fe2::EnrichmentActivationProbe p{
        .site_kind = fe2::LocalModelKind::continuum_smeared,
        .damage_index = 0.95,
        .principal_strain_magnitude = 1.0e-2,
        .macro_load_step = 50};
    CHECK(!fe2::should_activate_enrichment(p, th));
    CHECK(fe2::classify_enrichment_activation(p, th) ==
          fe2::EnrichmentActivationReason::rejected_unsupported_site_kind);
}

TEST_CASE("an XFEM site before the activation step is rejected") {
    fe2::EnrichmentActivationThresholds th{};
    fe2::EnrichmentActivationProbe p{
        .site_kind = fe2::LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.5,
        .principal_strain_magnitude = 1.0e-2,
        .macro_load_step = 5};
    CHECK(!fe2::should_activate_enrichment(p, th));
    CHECK(fe2::classify_enrichment_activation(p, th) ==
          fe2::EnrichmentActivationReason::rejected_below_macro_step_gate);
}

TEST_CASE("an undamaged XFEM site is rejected") {
    fe2::EnrichmentActivationThresholds th{};
    fe2::EnrichmentActivationProbe p{
        .site_kind = fe2::LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.05,
        .principal_strain_magnitude = 1.0e-2,
        .macro_load_step = 20};
    CHECK(!fe2::should_activate_enrichment(p, th));
    CHECK(fe2::classify_enrichment_activation(p, th) ==
          fe2::EnrichmentActivationReason::rejected_below_damage_threshold);
}

TEST_CASE("a damaged XFEM site with a small principal strain is rejected") {
    fe2::EnrichmentActivationThresholds th{};
    fe2::EnrichmentActivationProbe p{
        .site_kind = fe2::LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.5,
        .principal_strain_magnitude = 1.0e-4,
        .macro_load_step = 20};
    CHECK(!fe2::should_activate_enrichment(p, th));
    CHECK(fe2::classify_enrichment_activation(p, th) ==
          fe2::EnrichmentActivationReason::
              rejected_below_principal_strain_threshold);
}

TEST_CASE("a site that passes every gate is activated") {
    fe2::EnrichmentActivationThresholds th{};
    fe2::EnrichmentActivationProbe p{
        .site_kind = fe2::LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.30,
        .principal_strain_magnitude = 5.0e-3,
        .macro_load_step = 12};
    CHECK(fe2::should_activate_enrichment(p, th));
    CHECK(fe2::classify_enrichment_activation(p, th) ==
          fe2::EnrichmentActivationReason::activated);
}

TEST_CASE("values equal to the thresholds pass the gates") {
    fe2::EnrichmentActivationThresholds th{};
    fe2::EnrichmentActivationProbe p{
        .site_kind = fe2::LocalModelKind::xfem_shifted_heaviside,
        .damage_index = th.damage_threshold,
        .principal_strain_magnitude = th.principal_strain_threshold,
        .macro_load_step = th.activation_macro_step};
    CHECK(fe2::should_activate_enrichment(p, th));
}

TEST_CASE("permissive thresholds activate a probe the defaults reject") {
    fe2::EnrichmentActivationProbe p{
        .site_kind = fe2::LocalModelKind::xfem_shifted_heaviside,
        .damage_index = 0.10,
        .principal_strain_magnitude = 1.0e-3,
        .macro_load_step = 5};
    CHECK(!fe2::should_activate_enrichment(p));
    fe2::EnrichmentActivationThresholds permissive{
        .damage_threshold = 0.05,
        .principal_strain_threshold = 5.0e-4,
        .activation_macro_step = 0};
    CHECK(fe2::should_activate_enrichment(p, permissive));
}
