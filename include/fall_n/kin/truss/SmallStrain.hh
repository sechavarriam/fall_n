// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Geometrically linear kinematics of a bar, kin::truss::SmallStrain: the axial small strain on
/// the reference axis.

#include <fall_n/kin/truss/Formulation.hh>

namespace fall_n::kin::truss {

/// Geometrically linear bar kinematics: ε = t · g on the reference axis, with the engineering
/// stress σ and no geometric stiffness.
///
/// The strain is the first-order part of every exact measure, so it holds for small
/// displacements and small rotations of the bar. It is the default of elem::Truss.
///
/// \ingroup kinematic_policies
struct SmallStrain {
    /// The strain is linear in the displacements; the tangent needs no stress.
    static constexpr bool is_linear = true;
};

static_assert(Formulation<SmallStrain>);

} // namespace fall_n::kin::truss
