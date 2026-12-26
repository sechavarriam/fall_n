// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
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

    /// ε = ln λ and its derivatives.
    ///
    /// \param lambda  stretch λ > 0 of the axis [-]
    [[nodiscard]] static Measure measure(double lambda) noexcept
    {
        return {.strain = std::log(lambda),
                .slope = 1.0 / lambda,
                .curvature = -1.0 / (lambda * lambda)};
    }
};

static_assert(Formulation<Logarithmic>);

} // namespace fall_n::kin::truss
