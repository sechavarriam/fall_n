// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Section properties of reinforced-concrete members: the St-Venant torsion constant of a solid
/// rectangle rc::torsion_constant, the area of a bar rc::bar_area and the initial modulus of
/// Kent–Park concrete rc::kent_park_modulus [KentPark1971_FlexuralMembersConfinedConcrete].

#include <algorithm>
#include <cmath>
#include <numbers>

namespace fall_n::rc {

/// St-Venant torsion constant of a solid rectangular section.
///
///   J ≈ a c³ [1/3 − 0.21 (c/a)(1 − (c/a)⁴/12)],
///
/// with a = max(width, height) and c = min(width, height). It is the closed-form approximation
/// of the series solution given by Roark's formulas (Young and Budynas, Roark's Formulas for
/// Stress and Strain, ch. 10), the formula of geom::Rectangle. For a square it gives
/// J = 0.1408 a⁴, where the series solution gives 0.1406 a⁴.
///
/// \param width   side along the local y axis [L]
/// \param height  side along the local z axis [L]
/// \return J [L⁴], symmetric in width and height
/// \pre width > 0 and height > 0 (not checked)
constexpr double torsion_constant(double width, double height) noexcept
{
    const double a = std::max(width, height);
    const double b = std::min(width, height);
    const double r = b / a;
    return a * b * b * b * (1.0 / 3.0 - 0.21 * r * (1.0 - r * r * r * r / 12.0));
}

/// Area of a circular bar from its diameter, A = π d²/4.
///
/// \param diameter  bar diameter d [L]
/// \return A [L²]
constexpr double bar_area(double diameter) noexcept
{
    return std::numbers::pi * diameter * diameter / 4.0;
}

} // namespace fall_n::rc

namespace fall_n::rc {

/// Initial elastic modulus of concrete in the Kent–Park law, E_c = 1000 f'c.
///
/// It is the initial slope 2 f'c/ε_c0 of the parabola with ε_c0 = 0.002
/// [KentPark1971_FlexuralMembersConfinedConcrete]. The elastic fiber sections use it as the
/// concrete fiber modulus, and every fiber section uses it for G and the torsional stiffness.
///
/// \param fpc  compressive strength f'c [F/L²], in MPa
/// \return E_c [F/L²], in MPa
constexpr double kent_park_modulus(double fpc) noexcept
{
    return 1000.0 * fpc;
}

} // namespace fall_n::rc
