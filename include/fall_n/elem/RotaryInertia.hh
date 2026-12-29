// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::RotaryInertia, the inertia that the rotations of a beam or of a shell have in the lumped
/// mass of an explicit analysis, with its output label to_string.

#include <string_view>

namespace fall_n::elem {

/// Inertia of the rotations in the lumped mass of an element with rotations (add_lumped_mass).
///
/// The rotation of a node about an axis has the inertia m r², with m the mass of the node and r²
/// the squared radius of gyration of the section about that axis: I/A for a beam and t²/12 for a
/// shell. The stable step of an explicit analysis is then of the order of the time in which a
/// shear wave crosses the thickness, which for a thin section is much shorter than the time across
/// an element. The scaled form raises r² to h²/8, with h the size of the element, and the step
/// is the one of an axial or a membrane wave [Hughes1978_ReducedSelectivePlates, Sec. 4.2]. It
/// changes the results by an amount of second order in h, since the rotary inertia of a thin
/// section takes almost no part in its low modes.
///
/// Model::set_rotary_inertia sets it on every element with rotations. The matrix of add_mass does
/// not depend on it.
enum class RotaryInertia {
    /// The inertia of the section, the default.
    physical,
    /// The larger of the inertia of the section and m h²/8, on the bending rotations of a beam and
    /// on the rotations of a shell. The torsion of a beam keeps the inertia of its section.
    scaled,
};

/// Label of a form of the rotary inertia, for reports and JSON output.
///
/// \param policy  the form
/// \return a view of a string literal; "unknown" for a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(RotaryInertia policy) noexcept
{
    switch (policy) {
    case RotaryInertia::physical:
        return "physical";
    case RotaryInertia::scaled:
        return "scaled";
    }
    return "unknown";
}

namespace detail {

/// Least squared radius of gyration of the bending rotations of an element of size h [L²]: h²/8
/// for the scaled form and 0 for the physical one.
///
/// \param policy  the form
/// \param size    size h of the element [L]
[[nodiscard]] constexpr double least_gyration(RotaryInertia policy, double size) noexcept
{
    return policy == RotaryInertia::scaled ? size * size / 8.0 : 0.0;
}

} // namespace detail

} // namespace fall_n::elem
