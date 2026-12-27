// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Total Lagrangian kinematics of a bar, kin::truss::TotalLagrangian: the Green–Lagrange strain
/// of the axis with the second Piola–Kirchhoff stress.

#include <fall_n/kin/truss/Formulation.hh>

namespace fall_n::kin::truss {

/// Total Lagrangian bar kinematics: the Green–Lagrange strain E = ½(λ² − 1) of the axis with the
/// second Piola–Kirchhoff stress S, both on the reference configuration
/// [BonetWood2008], [Crisfield1991_NLFEA_Vol1, Ch. 3].
///
/// In terms of the displacement, E = t · g + ½ g · g. The axial force is N = A S λ and the
/// geometric stiffness is A S I per unit reference length.
///
/// \ingroup kinematic_policies
struct TotalLagrangian {
    /// The strain is not linear in the displacements; the tangent has a geometric part.
    static constexpr bool is_linear = false;

    /// E = ½(λ² − 1) and its derivatives. The strain is q itself.
    ///
    /// \param at  stretch of the axis, with λ > 0
    [[nodiscard]] static constexpr Measure measure(const Stretch& at) noexcept
    {
        return {.strain = at.green, .slope = at.lambda, .curvature = 1.0};
    }
};

static_assert(Formulation<TotalLagrangian>);

} // namespace fall_n::kin::truss
