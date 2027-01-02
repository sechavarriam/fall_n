// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Corotational kinematics of a bar, kin::truss::Corotational: the engineering strain along
/// the current axis with the nominal stress.

#include <fall_n/kin/truss/Formulation.hh>

namespace fall_n::kin::truss {

/// Corotational bar kinematics: the engineering strain e = λ − 1 measured along the current
/// axis, with the nominal stress, the axial force over the reference area
/// [Crisfield1991_NLFEA_Vol1, Ch. 3].
///
/// The rigid rotation of the bar leaves e unchanged, so a law calibrated at small strains gives
/// the response of a bar under any rotation. For a bar of two nodes it is the classical
/// corotational truss: N = A σ(e) along the current axis and the geometric stiffness
/// (N/l)(I − n nᵀ), with l the current length.
///
/// \ingroup kinematic_policies
struct Corotational {
    /// The strain is not linear in the displacements; the tangent has a geometric part.
    static constexpr bool is_linear = false;

    /// e = λ − 1 and its derivatives. The strain is formed as 2q/(1 + λ), which is λ − 1
    /// without the difference of two numbers close to one.
    ///
    /// \param at  stretch of the axis, with λ > 0
    [[nodiscard]] static constexpr Measure measure(const Stretch& at) noexcept
    {
        return {.strain = 2.0 * at.green / (1.0 + at.lambda), .slope = 1.0, .curvature = 0.0};
    }
};

static_assert(Formulation<Corotational>);

} // namespace fall_n::kin::truss
