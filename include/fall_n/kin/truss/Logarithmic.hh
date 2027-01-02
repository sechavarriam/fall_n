// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Logarithmic kinematics of a bar, kin::truss::Logarithmic: the true strain of the axis with
/// the Kirchhoff stress.

#include <cmath>

#include <fall_n/kin/truss/Formulation.hh>

namespace fall_n::kin::truss {

/// Logarithmic bar kinematics: the true strain ε = ln λ with the Kirchhoff stress τ, the Cauchy
/// stress times the volume ratio [BonetWood2008].
///
/// The true strain is additive along a loading history, and τ equals the Cauchy stress while
/// the volume does not change, which is the usual hypothesis for the plastic flow of metals. So
/// it is the pair of a law fitted to a true stress–true strain curve. The element works per unit
/// reference volume and supposes nothing about the change of the area.
///
/// \ingroup kinematic_policies
struct Logarithmic {
    /// The strain is not linear in the displacements; the tangent has a geometric part.
    static constexpr bool is_linear = false;

    /// ε = ln λ and its derivatives. The strain is formed as ½ ln(1 + 2q) with std::log1p,
    /// which keeps the digits of a small strain.
    ///
    /// \param at  stretch of the axis, with λ > 0
    [[nodiscard]] static Measure measure(const Stretch& at) noexcept
    {
        return {.strain = 0.5 * std::log1p(2.0 * at.green),
                .slope = 1.0 / at.lambda,
                .curvature = -1.0 / (at.lambda * at.lambda)};
    }
};

static_assert(Formulation<Logarithmic>);

} // namespace fall_n::kin::truss
