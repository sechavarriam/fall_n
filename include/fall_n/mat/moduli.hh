// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::shear_modulus, the shear modulus of an isotropic material from its Young's modulus and
/// Poisson's ratio.

namespace fall_n::mat {

/// Shear modulus of an isotropic material, G = E / (2 (1 + ν)).
///
/// \param E   Young's modulus [F/L²]
/// \param nu  Poisson's ratio ν [-]
/// \return    shear modulus G [F/L²]
/// \pre ν > −1 (not checked)
constexpr double shear_modulus(double E, double nu) noexcept
{
    return E / (2.0 * (1.0 + nu));
}

} // namespace fall_n::mat
