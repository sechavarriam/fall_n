// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::detail::require_poisson_ratio and mat::detail::require_young_modulus, the checks of
/// Poisson's ratio and Young's modulus that isotropic laws run before they compute the Lamé
/// parameters from E and ν.

#include <format>
#include <string_view>

#include <fall_n/Error.hh>

namespace fall_n::mat::detail {

/// Requires −1 < ν < ½, the open range in which the isotropic elastic tangent is positive
/// definite.
///
/// λ = Eν / ((1 + ν)(1 − 2ν)) and κ = E / (3(1 − 2ν)) are infinite at ν = ½, and λ and
/// G = E / (2(1 + ν)) are at ν = −1.
///
/// \param where  name of the law, first in the message
/// \param nu     Poisson's ratio ν [-]
/// \throws fall_n::Error of kind input when ν is outside the range or is not a number
constexpr void require_poisson_ratio(std::string_view where, double nu)
{
    if (!(nu > -1.0 && nu < 0.5)) {
        throw Error{
            ErrorKind::input,
            std::format(
                "{}: Poisson's ratio is {} and must lie between -1 and 0.5, both excluded; for a "
                "nearly incompressible material use a value such as 0.499",
                where, nu)};
    }
}

/// Requires E > 0, without which the isotropic elastic tangent has no stiffness or a negative
/// one.
///
/// \param where  name of the law, first in the message
/// \param E      Young's modulus [F/L²]
/// \throws fall_n::Error of kind input when E is not positive or is not a number
constexpr void require_young_modulus(std::string_view where, double E)
{
    if (!(E > 0.0)) {
        throw Error{ErrorKind::input,
                    std::format("{}: Young's modulus is {} and must be positive", where, E)};
    }
}

} // namespace fall_n::mat::detail
