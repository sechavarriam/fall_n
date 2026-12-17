#ifndef FALL_N_SRC_RECONSTRUCTION_LOCAL_VTK_OUTPUT_PROFILE_HH
#define FALL_N_SRC_RECONSTRUCTION_LOCAL_VTK_OUTPUT_PROFILE_HH

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::io::vtk {

// Files and arrays written by the local-model VTK writer.
//   minimal  the mesh only: no quadrature-point arrays, no crack or rebar files
//   padded   everything, plus damage and crack arrays filled with their
//            neutral values where a law does not provide them, so every
//            site writes the same quadrature-point arrays
//   full     everything a law provides, without padding
enum class OutputLevel {
    minimal,
    padded,
    full
};

enum class CrackFilter {
    all,
    visible,
    both
};

// Quadrature-point arrays written by the local-model VTK writer.
//   damage   equivalent plastic strain, damage and crack arrays
//   compact  the damage set plus the main stress and strain scalars
//   full     every quadrature-point array
enum class FieldSet {
    damage,
    compact,
    full
};

enum class Placement {
    reference,
    current,
    both
};

[[nodiscard]] constexpr std::array<util::Label<OutputLevel>, 3> labels(OutputLevel) noexcept
{
    using enum OutputLevel;
    return {{{minimal, "minimal"},
             {padded, "padded"},
             {full, "full"}}};
}
static_assert(util::is_complete(labels(OutputLevel{})));

[[nodiscard]] constexpr std::string_view to_string(OutputLevel profile) noexcept
{
    return util::to_string(profile);
}

[[nodiscard]] constexpr std::array<util::Label<CrackFilter>, 3> labels(CrackFilter) noexcept
{
    using enum CrackFilter;
    return {{{all, "all"},
             {visible, "visible"},
             {both, "both"}}};
}
static_assert(util::is_complete(labels(CrackFilter{})));

[[nodiscard]] constexpr std::string_view to_string(CrackFilter mode) noexcept
{
    return util::to_string(mode);
}

[[nodiscard]] constexpr std::array<util::Label<FieldSet>, 3> labels(FieldSet) noexcept
{
    using enum FieldSet;
    return {{{damage, "damage"},
             {compact, "compact"},
             {full, "full"}}};
}
static_assert(util::is_complete(labels(FieldSet{})));

[[nodiscard]] constexpr std::string_view to_string(FieldSet profile) noexcept
{
    return util::to_string(profile);
}

[[nodiscard]] constexpr std::array<util::Label<Placement>, 3> labels(Placement) noexcept
{
    using enum Placement;
    return {{{reference, "reference"},
             {current, "current"},
             {both, "both"}}};
}
static_assert(util::is_complete(labels(Placement{})));

[[nodiscard]] constexpr std::string_view to_string(Placement frame) noexcept
{
    return util::to_string(frame);
}

namespace detail {

// Lower case, '-' read as '_'; then exactly one of the labels of E.
template <class E>
[[nodiscard]] E parse_label(std::string_view raw, const char* option)
{
    std::string value{raw};
    std::ranges::transform(value, value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    std::ranges::replace(value, '-', '_');

    if (const auto parsed = util::from_string<E>(value)) {
        return *parsed;
    }
    std::string message = std::string{"Unknown "} + option + ". Use";
    const auto texts = util::label_texts<E>();
    for (std::size_t i = 0; i < texts.size(); ++i) {
        message += (i == 0) ? " " : (i + 1 == texts.size() ? " or " : ", ");
        message += texts[i];
    }
    message += ".";
    throw std::invalid_argument(message);
}

} // namespace detail

[[nodiscard]] inline OutputLevel
parse_local_vtk_output_profile(std::string_view raw)
{
    return detail::parse_label<OutputLevel>(
        raw, "--local-vtk-profile");
}

[[nodiscard]] inline CrackFilter
parse_local_vtk_crack_filter_mode(std::string_view raw)
{
    return detail::parse_label<CrackFilter>(
        raw, "--local-vtk-crack-filter-mode");
}

[[nodiscard]] inline FieldSet
parse_local_vtk_gauss_field_profile(std::string_view raw)
{
    return detail::parse_label<FieldSet>(
        raw, "--local-vtk-gauss-fields");
}

[[nodiscard]] inline Placement
parse_local_vtk_placement_frame(std::string_view raw)
{
    return detail::parse_label<Placement>(
        raw, "--local-vtk-placement-frame");
}

}  // namespace fall_n::io::vtk

#endif // FALL_N_SRC_RECONSTRUCTION_LOCAL_VTK_OUTPUT_PROFILE_HH
