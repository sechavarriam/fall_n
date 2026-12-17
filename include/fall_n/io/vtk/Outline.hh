#pragma once

/// \file
/// Cross-section outlines that FrameExporter sweeps along a beam axis to draw the beam as a
/// solid (the concept Outline, RectangleOutline and CircularSectionProfile), and the samples
/// through a shell thickness that it draws as lines (the concept Thickness and
/// ThicknessSamples). Outline points are coordinates (y, z) in the local section axes of the
/// element frame; thickness samples are fractions of the shell thickness.

#include <array>
#include <cstddef>
#include <numbers>
#include <type_traits>
#include <concepts>
#include <cmath>

namespace fall_n::io::vtk {

/// Closed polygon in the plane of a beam cross-section, given as a ring of points (y, z).
///
/// FrameExporter places the ring at every station of a beam axis and joins point i of one ring
/// to point i of the next with quadrilaterals, so a model returns the same number of points at
/// every station, ordered around the outline. The ring closes implicitly: the last point
/// connects to the first. The origin of (y, z) is the origin of the section axes, the point
/// of the beam axis.
///
/// Requirements on P:
///  - P::local_dim: dimension of a point, 2 (declared for symmetry with Thickness; the
///    exporters do not read it);
///  - p.num_points(): number of points of the ring;
///  - p.point(i), for i < num_points(): point i as {y, z} in the local section axes [L].
template <typename P>
concept Outline = requires(const P& p, std::size_t i) {
    { P::local_dim } -> std::convertible_to<std::size_t>;
    { p.num_points() } -> std::convertible_to<std::size_t>;
    { p.point(i) } -> std::same_as<std::array<double, 2>>;
};

/// Ordered samples through the thickness of a shell, as fractions ζ of the thickness t.
///
/// The sample k lies at the signed distance z = ζ_k t from the mid-surface along the local
/// normal e₃ of the element frame; ζ = −½ is the bottom face and ζ = ½ the top face.
///
/// Requirements on P:
///  - P::local_dim: dimension of a sample, 1 (the exporters do not read it);
///  - p.num_offsets(): number of samples;
///  - p.offset(i), for i < num_offsets(): fraction ζ_i of the thickness [-].
///
/// FrameExporter calls num_offsets() through the type, ThicknessProfileT::num_offsets(), so a
/// model used with it declares that function static; the concept does not require it.
template <typename P>
concept Thickness = requires(const P& p, std::size_t i) {
    { P::local_dim } -> std::convertible_to<std::size_t>;
    { p.num_offsets() } -> std::convertible_to<std::size_t>;
    { p.offset(i) } -> std::convertible_to<double>;
};

/// Rectangle of width b along the local y axis and height h along the local z axis, centered
/// at the origin of the section axes; models Outline.
///
/// The ring holds 4 (SamplesPerEdge + 1) points: the four corners and SamplesPerEdge evenly
/// spaced points inside each edge. It starts at the corner (−b/2, −h/2) and runs
/// counterclockwise in the (y, z) plane: along z = −h/2, up y = b/2, back along z = h/2 and
/// down y = −b/2. Interior edge points let the swept surface carry the variation of the
/// recovered fields along each face.
///
/// \tparam SamplesPerEdge  number of points inside each edge, between its two corners
template <std::size_t SamplesPerEdge = 1>
class RectangleOutline {
    /// Number of segments of each edge, SamplesPerEdge + 1.
    static constexpr std::size_t segments_per_edge = SamplesPerEdge + 1;
    /// Number of points of the ring, 4 segments_per_edge.
    static constexpr std::size_t ring_size = 4 * segments_per_edge;

    double width_{1.0};   ///< width b along the local y axis [L]
    double height_{1.0};  ///< height h along the local z axis [L]

    /// Ring of the unit square [−½, ½]², in the order of the class description [-].
    static consteval auto unit_ring() {
        std::array<std::array<double, 2>, ring_size> pts{};
        std::size_t k = 0;

        for (std::size_t i = 0; i < segments_per_edge; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(segments_per_edge);
            pts[k++] = {-0.5 + t, -0.5};
        }
        for (std::size_t i = 0; i < segments_per_edge; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(segments_per_edge);
            pts[k++] = {0.5, -0.5 + t};
        }
        for (std::size_t i = 0; i < segments_per_edge; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(segments_per_edge);
            pts[k++] = {0.5 - t, 0.5};
        }
        for (std::size_t i = 0; i < segments_per_edge; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(segments_per_edge);
            pts[k++] = {-0.5, 0.5 - t};
        }

        return pts;
    }

    /// Unit ring, computed at compile time and scaled by (b, h) in point().
    static constexpr auto unit_ring_ = unit_ring();

public:
    /// Dimension of a ring point (y, z).
    static constexpr std::size_t local_dim = 2;

    /// Unit square, b = h = 1 [L].
    constexpr RectangleOutline() = default;

    /// Rectangle of the given width and height.
    ///
    /// \param width   width b along the local y axis [L]
    /// \param height  height h along the local z axis [L]
    /// \pre width > 0 and height > 0 (not checked)
    constexpr RectangleOutline(double width, double height)
        : width_{width}, height_{height} {}

    /// Width b along the local y axis [L].
    [[nodiscard]] constexpr double width() const noexcept { return width_; }
    /// Height h along the local z axis [L].
    [[nodiscard]] constexpr double height() const noexcept { return height_; }

    /// Number of points of the ring, 4 (SamplesPerEdge + 1).
    [[nodiscard]] static consteval std::size_t num_points() noexcept {
        return ring_size;
    }

    /// Point i of the ring as {y, z} in the local section axes [L].
    ///
    /// \pre i < num_points() (not checked)
    [[nodiscard]] constexpr std::array<double, 2> point(std::size_t i) const noexcept {
        const auto& p = unit_ring_[i];
        return {p[0] * width_, p[1] * height_};
    }
};

}  // namespace fall_n::io::vtk

namespace fall_n::io::vtk::detail {

/// True when T is a RectangleOutline; read by is_rectangular_section_profile_v.
template <typename T>
struct is_rectangle : std::false_type {};

/// True for every RectangleOutline<SamplesPerEdge>.
template <std::size_t SamplesPerEdge>
struct is_rectangle<RectangleOutline<SamplesPerEdge>>
    : std::true_type {};

}  // namespace fall_n::io::vtk::detail

namespace fall_n::io::vtk {

/// True when T is a RectangleOutline. detail::fit_outline resizes only such outlines to the
/// section of each station; any other outline is drawn as given.
template <typename T>
inline constexpr bool is_rectangular_section_profile_v =
    detail::is_rectangle<T>::value;

/// Circle of radius r centered at the origin of the section axes, sampled as a regular
/// polygon; models Outline.
///
/// Point i lies at the angle 2π i / Segments, measured counterclockwise from the local y axis
/// in the (y, z) plane. The exporters draw it with the radius given here at every station,
/// since detail::fit_outline does not resize it.
///
/// Known limitation: unit_ring() calls std::cos and std::sin in a constant evaluation, which
/// standard C++ allows only from C++26; GCC accepts it as an extension.
///
/// \tparam Segments  number of points of the ring
template <std::size_t Segments = 24>
class CircularSectionProfile {
    double radius_{0.5};  ///< radius r [L]

    /// Ring of the unit circle, (cos a_i, sin a_i) with a_i = 2π i / Segments [-].
    static consteval auto unit_ring() {
        std::array<std::array<double, 2>, Segments> pts{};
        for (std::size_t i = 0; i < Segments; ++i) {
            const double a =
                2.0 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(Segments);
            pts[i] = {std::cos(a), std::sin(a)};
        }
        return pts;
    }

    /// Unit ring, computed at compile time and scaled by r in point().
    static constexpr auto unit_ring_ = unit_ring();

public:
    /// Dimension of a ring point (y, z).
    static constexpr std::size_t local_dim = 2;

    /// Circle of radius 0.5, diameter 1 [L].
    constexpr CircularSectionProfile() = default;
    /// Circle of the given radius.
    ///
    /// \param radius  radius r [L]
    /// \pre radius > 0 (not checked)
    constexpr explicit CircularSectionProfile(double radius) : radius_{radius} {}

    /// Radius r [L].
    [[nodiscard]] constexpr double radius() const noexcept { return radius_; }

    /// Number of points of the ring, Segments.
    [[nodiscard]] static consteval std::size_t num_points() noexcept {
        return Segments;
    }

    /// Point i of the ring as {y, z} = r (cos a_i, sin a_i) in the local section axes [L].
    ///
    /// \pre i < num_points() (not checked)
    [[nodiscard]] constexpr std::array<double, 2> point(std::size_t i) const noexcept {
        const auto& p = unit_ring_[i];
        return {p[0] * radius_, p[1] * radius_};
    }
};

/// Samples evenly spaced through the shell thickness, bottom face to top face; models
/// Thickness.
///
/// The fractions are ζ_k = −½ + k / (Samples − 1), k = 0, …, Samples − 1, so the first and last
/// samples lie on the faces and an odd Samples puts one sample on the mid-surface.
///
/// \tparam Samples  number of samples, at least 2 (checked at compile time)
template <std::size_t Samples = 3>
class ThicknessSamples {
    static_assert(Samples >= 2, "ShellThicknessProfile needs at least two samples.");

    /// Fractions ζ_k of the thickness, computed at compile time [-].
    static consteval auto reference_offsets() {
        std::array<double, Samples> out{};
        for (std::size_t i = 0; i < Samples; ++i) {
            out[i] = -0.5 + static_cast<double>(i) / static_cast<double>(Samples - 1);
        }
        return out;
    }

    /// Fractions ζ_k of the thickness, in order from the bottom face [-].
    static constexpr auto offsets_ = reference_offsets();

public:
    /// Dimension of a sample, the single coordinate ζ.
    static constexpr std::size_t local_dim = 1;

    /// Number of samples, Samples.
    [[nodiscard]] static consteval std::size_t num_offsets() noexcept {
        return Samples;
    }

    /// Fraction ζ_i of the thickness of sample i, in [−½, ½] [-].
    ///
    /// \pre i < num_offsets() (not checked)
    [[nodiscard]] constexpr double offset(std::size_t i) const noexcept {
        return offsets_[i];
    }
};

}  // namespace fall_n::io::vtk
