// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Kind of the local model of a two-scale (FE²) site, fe2::LocalKind, with its label table and
/// the predicate fe2::is_enrichable that gates the activation of XFEM enrichment
/// (fe2/Activation.hh). The XFEM kind follows [XFEM_Original_Moes1999].

#include <array>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

/// Kind of the local model that represents a two-scale site.
///
/// A plain tag that a driver reads without a query of the dynamic type of the local model. The
/// values written to files are the labels of labels(LocalKind).
enum class LocalKind {
    unspecified = 0, ///< not set; the value of a default-constructed SiteIndicators
    continuum,       ///< smeared-crack continuum block without enrichment
    xfem,            ///< continuum block with shifted-Heaviside XFEM enrichment
    external,        ///< local response computed by an external program, used as a reference
};

/// Label table of LocalKind, found by argument-dependent lookup (util::Label).
///
/// The labels are an output schema: "unspecified", "continuum_smeared",
/// "xfem_shifted_heaviside" and "external_solver_control".
[[nodiscard]] constexpr std::array<util::Label<LocalKind>, 4> labels(LocalKind) noexcept
{
    using enum LocalKind;
    return {{{unspecified, "unspecified"},
             {continuum, "continuum_smeared"},
             {xfem, "xfem_shifted_heaviside"},
             {external, "external_solver_control"}}};
}
static_assert(util::is_complete(labels(LocalKind{})));

/// Label of a LocalKind from labels(LocalKind).
///
/// \param k  kind of the local model
/// \return the label, a view of a string literal
[[nodiscard]] constexpr std::string_view to_string(LocalKind k) noexcept
{
    return util::to_string(k);
}

/// Whether a local model of kind k can receive XFEM enriched degrees of freedom.
///
/// Only LocalKind::xfem can; can_enrich and check_activation reject every other kind first.
///
/// \param k  kind of the local model
/// \return true for LocalKind::xfem
[[nodiscard]] constexpr bool is_enrichable(LocalKind k) noexcept
{
    return k == LocalKind::xfem;
}

} // namespace fall_n::fe2
