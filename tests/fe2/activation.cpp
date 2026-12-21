// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the labels of the local model kinds, which kinds can be enriched, and the gates that
// decide when a local site activates XFEM enrichment.

#include "doctest.h"

#include <fall_n/fe2/Activation.hh>
#include <fall_n/fe2/LocalKind.hh>

using namespace fall_n;

TEST_CASE("local model kind labels and enrichment predicate")
{
    using fall_n::fe2::LocalKind;
    using fall_n::fe2::to_string;
    using fall_n::fe2::is_enrichable;

    CHECK(fall_n::fe2::to_string(fall_n::fe2::LocalKind::xfem) == "xfem_shifted_heaviside");
    CHECK(fall_n::fe2::to_string(fall_n::fe2::LocalKind::continuum) == "continuum_smeared");

    CHECK(fall_n::fe2::is_enrichable(fall_n::fe2::LocalKind::xfem));
    CHECK(!fall_n::fe2::is_enrichable(fall_n::fe2::LocalKind::continuum));
    CHECK(!fall_n::fe2::is_enrichable(fall_n::fe2::LocalKind::external));
}

TEST_CASE("default activation thresholds")
{
    fe2::EnrichmentOptions th{};
    CHECK(th.min_damage == 0.20);
    CHECK(th.first_step == 10);
}

TEST_CASE("a continuum smeared site is never a candidate")
{
    // Rejected even with high damage.
    fe2::EnrichmentOptions th{};
    fe2::SiteIndicators p{.kind = fe2::LocalKind::continuum,
                          .damage = 0.95,
                          .principal_strain = 1.0e-2,
                          .macro_step = 50};
    CHECK(!fe2::can_enrich(p, th));
    CHECK(fe2::check_activation(p, th) == fe2::Activation::unsupported);
}

TEST_CASE("an XFEM site before the activation step is rejected")
{
    fe2::EnrichmentOptions th{};
    fe2::SiteIndicators p{
        .kind = fe2::LocalKind::xfem, .damage = 0.5, .principal_strain = 1.0e-2, .macro_step = 5};
    CHECK(!fe2::can_enrich(p, th));
    CHECK(fe2::check_activation(p, th) == fe2::Activation::early_step);
}

TEST_CASE("an undamaged XFEM site is rejected")
{
    fe2::EnrichmentOptions th{};
    fe2::SiteIndicators p{
        .kind = fe2::LocalKind::xfem, .damage = 0.05, .principal_strain = 1.0e-2, .macro_step = 20};
    CHECK(!fe2::can_enrich(p, th));
    CHECK(fe2::check_activation(p, th) == fe2::Activation::low_damage);
}

TEST_CASE("a damaged XFEM site with a small principal strain is rejected")
{
    fe2::EnrichmentOptions th{};
    fe2::SiteIndicators p{
        .kind = fe2::LocalKind::xfem, .damage = 0.5, .principal_strain = 1.0e-4, .macro_step = 20};
    CHECK(!fe2::can_enrich(p, th));
    CHECK(fe2::check_activation(p, th) == fe2::Activation::low_strain);
}

TEST_CASE("a site that passes every gate is activated")
{
    fe2::EnrichmentOptions th{};
    fe2::SiteIndicators p{
        .kind = fe2::LocalKind::xfem, .damage = 0.30, .principal_strain = 5.0e-3, .macro_step = 12};
    CHECK(fe2::can_enrich(p, th));
    CHECK(fe2::check_activation(p, th) == fe2::Activation::activated);
}

TEST_CASE("values equal to the thresholds pass the gates")
{
    fe2::EnrichmentOptions th{};
    fe2::SiteIndicators p{.kind = fe2::LocalKind::xfem,
                          .damage = th.min_damage,
                          .principal_strain = th.min_strain,
                          .macro_step = th.first_step};
    CHECK(fe2::can_enrich(p, th));
}

TEST_CASE("permissive thresholds activate a probe the defaults reject")
{
    fe2::SiteIndicators p{
        .kind = fe2::LocalKind::xfem, .damage = 0.10, .principal_strain = 1.0e-3, .macro_step = 5};
    CHECK(!fe2::can_enrich(p));
    fe2::EnrichmentOptions permissive{.min_damage = 0.05, .min_strain = 5.0e-4, .first_step = 0};
    CHECK(fe2::can_enrich(p, permissive));
}
