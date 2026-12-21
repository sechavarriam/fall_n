// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Lumping, the form of the mass matrix that an element assembles (consistent, row-sum
/// lumped or nodal lumped), with its output label to_string and the test is_lumped
/// [Hughes2000_FEMlinearStaticDynamic].

#include <string_view>

namespace fall_n::elem {

/// Form of the mass matrix that an element assembles in add_mass.
///
/// The form is chosen apart from the kinematics: the same Timoshenko interpolation can carry a
/// consistent mass or one of two diagonal masses. This matters when results are compared with
/// programs whose default mass is nodal rather than consistent. TimoshenkoBeam is the element
/// that offers the choice. The others (Beam, Truss, Shell, Continuum and xfem::Continuum)
/// assemble the consistent form only and have no set_lumping, so they ignore it.
/// Model::set_lumping sets it on every element that offers it and Model::assemble_mass
/// assembles the result.
enum class Lumping {
    /// Consistent mass M_e = ∫ ρ Nᵀ N dV with the interpolation N of the element
    /// [Hughes2000_FEMlinearStaticDynamic]; for TimoshenkoBeam, ∫ ρ A Nᵀ N ds over the
    /// translations.
    consistent,
    /// Row-sum lumping: the diagonal matrix with M_ii = Σ_j M_ij of the consistent mass
    /// [Hughes2000_FEMlinearStaticDynamic].
    row_sum,
    /// Nodal lumping: the total mass of the element split among its nodes with positive
    /// weights and placed on the translations; the rotations carry no inertia. TimoshenkoBeam
    /// gives each end node half the share of an interior node.
    nodal,
};

/// Label of a mass form, for reports and JSON output.
///
/// The labels are fixed strings of the output schema; those of row_sum and nodal are longer
/// than the enumerator names.
///
/// \param policy  the form
/// \return a view of a string literal; "unknown" for a value outside the enumeration
[[nodiscard]] inline constexpr std::string_view to_string(Lumping policy) noexcept
{
    switch (policy) {
    case Lumping::consistent:
        return "consistent";
    case Lumping::row_sum:
        return "row_sum_lumped";
    case Lumping::nodal:
        return "positive_nodal_lumped";
    }
    return "unknown";
}

/// True when the form gives a diagonal mass matrix, that is, for row_sum and nodal.
///
/// \param policy  the form
[[nodiscard]] inline constexpr bool is_lumped(Lumping policy) noexcept
{
    return policy == Lumping::row_sum || policy == Lumping::nodal;
}

} // namespace fall_n::elem
