#pragma once

/// \file
/// Options of the VTK output of the local models of a two-scale analysis: OutputLevel,
/// CrackFilter, FieldSet and Placement, with their label tables and to_string, and the
/// parsers parse_local_vtk_* that read them from command-line option values.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>

#include <fall_n/Error.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::io::vtk {

/// Files and arrays that the local-model VTK writer produces at each snapshot.
enum class OutputLevel {
    /// The mesh file only: no quadrature-point arrays or file, and no crack or reinforcement
    /// files.
    minimal,
    /// Everything, plus the damage and crack arrays filled with neutral values where a law does
    /// not provide them, so that every local model writes the same quadrature-point arrays.
    padded,
    /// Everything a law provides, without padding.
    full
};

/// Crack-plane files that the local-model VTK writer produces at each snapshot, unless the
/// OutputLevel is minimal.
enum class CrackFilter {
    /// Every crack record, in `<prefix>_cracks.vtu`.
    all,
    /// The cracks whose opening exceeds the visibility threshold, in
    /// `<prefix>_cracks_visible.vtu`.
    visible,
    /// Both files.
    both
};

/// Quadrature-point arrays (prefix qp_) that io::vtk::ModelExporter writes for a local model.
enum class FieldSet {
    /// Equivalent plastic strain, damage and the crack arrays.
    damage,
    /// The damage set plus the von Mises, mean and octahedral shear stress, the normal stresses
    /// and strains, and the equivalent and volumetric strain.
    compact,
    /// Every quadrature-point array.
    full
};

/// Configuration in which the local-model mesh and quadrature points are placed.
enum class Placement {
    reference,  ///< reference coordinates X
    current,    ///< current coordinates x = X + u
    /// Reference coordinates, plus a second set of files, named with "_current", in current
    /// coordinates.
    both
};

/// Label table of OutputLevel: "minimal", "padded" and "full", the values accepted by
/// parse_local_vtk_output_profile.
[[nodiscard]] constexpr std::array<util::Label<OutputLevel>, 3> labels(OutputLevel) noexcept
{
    using enum OutputLevel;
    return {{{minimal, "minimal"},
             {padded, "padded"},
             {full, "full"}}};
}
static_assert(util::is_complete(labels(OutputLevel{})));

/// Label of an output level, as listed by labels(OutputLevel).
[[nodiscard]] constexpr std::string_view to_string(OutputLevel profile) noexcept
{
    return util::to_string(profile);
}

/// Label table of CrackFilter: "all", "visible" and "both", the values accepted by
/// parse_local_vtk_crack_filter_mode.
[[nodiscard]] constexpr std::array<util::Label<CrackFilter>, 3> labels(CrackFilter) noexcept
{
    using enum CrackFilter;
    return {{{all, "all"},
             {visible, "visible"},
             {both, "both"}}};
}
static_assert(util::is_complete(labels(CrackFilter{})));

/// Label of a crack filter, as listed by labels(CrackFilter).
[[nodiscard]] constexpr std::string_view to_string(CrackFilter mode) noexcept
{
    return util::to_string(mode);
}

/// Label table of FieldSet: "damage", "compact" and "full", the values accepted by
/// parse_local_vtk_gauss_field_profile.
[[nodiscard]] constexpr std::array<util::Label<FieldSet>, 3> labels(FieldSet) noexcept
{
    using enum FieldSet;
    return {{{damage, "damage"},
             {compact, "compact"},
             {full, "full"}}};
}
static_assert(util::is_complete(labels(FieldSet{})));

/// Label of a field set, as listed by labels(FieldSet).
[[nodiscard]] constexpr std::string_view to_string(FieldSet profile) noexcept
{
    return util::to_string(profile);
}

/// Label table of Placement: "reference", "current" and "both", the values accepted by
/// parse_local_vtk_placement_frame.
[[nodiscard]] constexpr std::array<util::Label<Placement>, 3> labels(Placement) noexcept
{
    using enum Placement;
    return {{{reference, "reference"},
             {current, "current"},
             {both, "both"}}};
}
static_assert(util::is_complete(labels(Placement{})));

/// Label of a placement, as listed by labels(Placement).
[[nodiscard]] constexpr std::string_view to_string(Placement frame) noexcept
{
    return util::to_string(frame);
}

namespace detail {

/// Reads an option value as an enumerator of E.
///
/// The value is lower-cased and '-' is read as '_'; the result must then equal one of the
/// labels of E.
///
/// \tparam E       enum that models util::Labelled
/// \param raw      value of the option
/// \param option   name of the option, for the error message; not null
/// \param who      qualified name of the caller, first in the error message
/// \return the enumerator whose label matches
/// \throws fall_n::Error of kind input naming the option and listing the labels of E when no
///         label matches
template <class E>
[[nodiscard]] E parse_label(std::string_view raw, const char* option, std::string_view who)
{
    std::string value{raw};
    std::ranges::transform(value, value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    std::ranges::replace(value, '-', '_');

    if (const auto parsed = util::from_string<E>(value)) {
        return *parsed;
    }
    std::string message = std::string{who} + ": Unknown " + option + ". Use";
    const auto texts = util::label_texts<E>();
    for (std::size_t i = 0; i < texts.size(); ++i) {
        message += (i == 0) ? " " : (i + 1 == texts.size() ? " or " : ", ");
        message += texts[i];
    }
    message += ".";
    throw Error{ErrorKind::input, message};
}

} // namespace detail

/// Reads the value of the option --local-vtk-profile as an OutputLevel (see
/// detail::parse_label).
///
/// \param raw  value of the option, read without regard to case and with '-' as '_'
/// \return the OutputLevel whose label matches
/// \throws fall_n::Error of kind input when the value is not a label of OutputLevel
[[nodiscard]] inline OutputLevel
parse_local_vtk_output_profile(std::string_view raw)
{
    return detail::parse_label<OutputLevel>(
        raw, "--local-vtk-profile", "fall_n::io::vtk::parse_local_vtk_output_profile");
}

/// Reads the value of the option --local-vtk-crack-filter-mode as a CrackFilter (see
/// detail::parse_label).
///
/// \param raw  value of the option, read without regard to case and with '-' as '_'
/// \return the CrackFilter whose label matches
/// \throws fall_n::Error of kind input when the value is not a label of CrackFilter
[[nodiscard]] inline CrackFilter
parse_local_vtk_crack_filter_mode(std::string_view raw)
{
    return detail::parse_label<CrackFilter>(
        raw, "--local-vtk-crack-filter-mode",
        "fall_n::io::vtk::parse_local_vtk_crack_filter_mode");
}

/// Reads the value of the option --local-vtk-gauss-fields as a FieldSet (see
/// detail::parse_label).
///
/// \param raw  value of the option, read without regard to case and with '-' as '_'
/// \return the FieldSet whose label matches
/// \throws fall_n::Error of kind input when the value is not a label of FieldSet
[[nodiscard]] inline FieldSet
parse_local_vtk_gauss_field_profile(std::string_view raw)
{
    return detail::parse_label<FieldSet>(
        raw, "--local-vtk-gauss-fields", "fall_n::io::vtk::parse_local_vtk_gauss_field_profile");
}

/// Reads the value of the option --local-vtk-placement-frame as a Placement (see
/// detail::parse_label).
///
/// \param raw  value of the option, read without regard to case and with '-' as '_'
/// \return the Placement whose label matches
/// \throws fall_n::Error of kind input when the value is not a label of Placement
[[nodiscard]] inline Placement
parse_local_vtk_placement_frame(std::string_view raw)
{
    return detail::parse_label<Placement>(
        raw, "--local-vtk-placement-frame", "fall_n::io::vtk::parse_local_vtk_placement_frame");
}

}  // namespace fall_n::io::vtk
