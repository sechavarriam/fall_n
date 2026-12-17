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
enum class LocalVTKOutputProfile {
    Minimal,
    Publication,
    Debug
};

enum class LocalVTKCrackFilterMode {
    All,
    Visible,
    Both
};

// Quadrature-point arrays written by the local-model VTK writer.
//   damage   equivalent plastic strain, damage and crack arrays
//   compact  the damage set plus the main stress and strain scalars
//   full     every quadrature-point array
enum class LocalVTKGaussFieldProfile {
    Visual,
    Minimal,
    Full
};

enum class LocalVTKPlacementFrame {
    Reference,
    Current,
    Both
};

[[nodiscard]] constexpr std::array<util::Label<LocalVTKOutputProfile>, 3> labels(LocalVTKOutputProfile) noexcept
{
    using enum LocalVTKOutputProfile;
    return {{{Minimal, "minimal"},
             {Publication, "padded"},
             {Debug, "full"}}};
}
static_assert(util::is_complete(labels(LocalVTKOutputProfile{})));

[[nodiscard]] constexpr std::string_view to_string(LocalVTKOutputProfile profile) noexcept
{
    return util::to_string(profile);
}

[[nodiscard]] constexpr std::array<util::Label<LocalVTKCrackFilterMode>, 3> labels(LocalVTKCrackFilterMode) noexcept
{
    using enum LocalVTKCrackFilterMode;
    return {{{All, "all"},
             {Visible, "visible"},
             {Both, "both"}}};
}
static_assert(util::is_complete(labels(LocalVTKCrackFilterMode{})));

[[nodiscard]] constexpr std::string_view to_string(LocalVTKCrackFilterMode mode) noexcept
{
    return util::to_string(mode);
}

[[nodiscard]] constexpr std::array<util::Label<LocalVTKGaussFieldProfile>, 3> labels(LocalVTKGaussFieldProfile) noexcept
{
    using enum LocalVTKGaussFieldProfile;
    return {{{Visual, "damage"},
             {Minimal, "compact"},
             {Full, "full"}}};
}
static_assert(util::is_complete(labels(LocalVTKGaussFieldProfile{})));

[[nodiscard]] constexpr std::string_view to_string(LocalVTKGaussFieldProfile profile) noexcept
{
    return util::to_string(profile);
}

[[nodiscard]] constexpr std::array<util::Label<LocalVTKPlacementFrame>, 3> labels(LocalVTKPlacementFrame) noexcept
{
    using enum LocalVTKPlacementFrame;
    return {{{Reference, "reference"},
             {Current, "current"},
             {Both, "both"}}};
}
static_assert(util::is_complete(labels(LocalVTKPlacementFrame{})));

[[nodiscard]] constexpr std::string_view to_string(LocalVTKPlacementFrame frame) noexcept
{
    return util::to_string(frame);
}

namespace detail {

// Lower case, '-' read as '_'; then exactly one of the labels of E.
template <class E>
[[nodiscard]] E parse_local_vtk_label(std::string_view raw, const char* option)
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

[[nodiscard]] inline LocalVTKOutputProfile
parse_local_vtk_output_profile(std::string_view raw)
{
    return detail::parse_local_vtk_label<LocalVTKOutputProfile>(
        raw, "--local-vtk-profile");
}

[[nodiscard]] inline LocalVTKCrackFilterMode
parse_local_vtk_crack_filter_mode(std::string_view raw)
{
    return detail::parse_local_vtk_label<LocalVTKCrackFilterMode>(
        raw, "--local-vtk-crack-filter-mode");
}

[[nodiscard]] inline LocalVTKGaussFieldProfile
parse_local_vtk_gauss_field_profile(std::string_view raw)
{
    return detail::parse_local_vtk_label<LocalVTKGaussFieldProfile>(
        raw, "--local-vtk-gauss-fields");
}

[[nodiscard]] inline LocalVTKPlacementFrame
parse_local_vtk_placement_frame(std::string_view raw)
{
    return detail::parse_local_vtk_label<LocalVTKPlacementFrame>(
        raw, "--local-vtk-placement-frame");
}

}  // namespace fall_n::io::vtk

#endif // FALL_N_SRC_RECONSTRUCTION_LOCAL_VTK_OUTPUT_PROFILE_HH
