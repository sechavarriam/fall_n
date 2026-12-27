// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Updated Lagrangian kinematics of a bar, kin::truss::UpdatedLagrangian: the Almansi strain of
/// the axis with the Cauchy stress on the current section, under constant volume.

#include <fall_n/kin/truss/Formulation.hh>

namespace fall_n::kin::truss {

/// Updated Lagrangian bar kinematics: the Almansi strain e = ½(1 − λ⁻²) of the axis with the
/// Cauchy stress σ on the current configuration, the pair of kin::UpdatedLagrangian
/// [BonetWood2008].
///
/// The Cauchy stress acts on the current area a, which a uniaxial law does not give. The
/// formulation supposes that the volume of the bar does not change, a λ = A, so the axial force
/// is N = σ A/λ. That is the usual hypothesis for the plastic flow of metals and it is not exact
/// for an elastic bar with ν ≠ ½. The stress conjugate to e per unit reference area is then λ² σ.
/// With the same hypothesis the Kirchhoff stress of kin::truss::Logarithmic is σ, so the two
/// formulations give the same force for the same stress. They differ in the strain that the
/// law reads, e here and ln λ there, so one law gives two different bars.
///
/// \ingroup kinematic_policies
struct UpdatedLagrangian {
    /// The strain is not linear in the displacements; the tangent has a geometric part.
    static constexpr bool is_linear = false;

    /// e = ½(1 − λ⁻²), its derivatives, and the factor λ² that turns σ into the stress conjugate
    /// to e per unit reference area. The strain is formed as q/λ².
    ///
    /// \param at  stretch of the axis, with λ > 0
    [[nodiscard]] static constexpr Measure measure(const Stretch& at) noexcept
    {
        const double inverse = 1.0 / at.lambda;
        const double inverse_2 = inverse * inverse;
        return {.strain = at.green * inverse_2,
                .slope = inverse_2 * inverse,
                .curvature = -3.0 * inverse_2 * inverse_2,
                .stress_factor = at.lambda * at.lambda,
                .factor_slope = 2.0 * at.lambda};
    }
};

static_assert(Formulation<UpdatedLagrangian>);

} // namespace fall_n::kin::truss
