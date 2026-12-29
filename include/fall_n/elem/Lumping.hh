// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Lumping, the form of the mass matrix that an element assembles (consistent, row-sum
/// lumped or nodal lumped), with its output label to_string and the test is_lumped
/// [Hughes2000_FEMlinearStaticDynamic], and elem::detail::lump, the rule with which an element
/// gives the diagonal mass of an explicit analysis.

#include <cstddef>
#include <string_view>

#include <Eigen/Core>

namespace fall_n::elem {

/// Form of the mass matrix that an element assembles in add_mass.
///
/// The form is chosen apart from the kinematics: the same Timoshenko interpolation can carry a
/// consistent mass or one of two diagonal masses. This matters when results are compared with
/// programs whose default mass is nodal rather than consistent. TimoshenkoBeam offers the three
/// forms. Continuum and Truss offer the consistent mass and one diagonal mass, that of their
/// add_lumped_mass, which both lumped forms give. The others (Beam, Shell, xfem::Continuum)
/// assemble the consistent form only. Model::set_lumping sets it on every element, and is a
/// usage error for a lumped form in a model with an element of one form.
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

namespace detail {

/// Diagonal mass of an element from its consistent mass matrix M_e, one entry per degree of
/// freedom of the element.
///
/// The entry of a degree of freedom is the sum of its row, m_i = Σ_j M_ij, when every row sum
/// of the element is positive [Hughes2000_FEMlinearStaticDynamic]. That holds for the Lagrange
/// cells of order 1 and 2 and for the linear simplex. Where a row sum is zero or negative, as
/// at the vertices of a serendipity cell and of a quadratic simplex, the diagonal of M_e is
/// scaled instead so that each direction keeps its mass,
///
///     m_i = M_ii · (Σ_{k∈d} Σ_j M_kj) / (Σ_{k∈d} M_kk)   for i in the direction d,
///
/// which is positive for any cell [Hughes2000_FEMlinearStaticDynamic]. Both rules keep the
/// mass of each direction. The choice is made element by element, by the sign of the row sums.
///
/// The degrees of freedom are ordered by node and, within a node, by direction.
///
/// \param consistent  consistent mass matrix of the element, n × n with n = nodes · directions
/// \param directions  degrees of freedom per node [-]
/// \return the n diagonal masses; all zero for a zero matrix
template <typename Derived>
[[nodiscard]] Eigen::VectorXd lump(const Eigen::MatrixBase<Derived>& consistent,
                                   std::size_t directions)
{
    const Eigen::Index n = consistent.rows();
    Eigen::VectorXd mass = consistent.rowwise().sum();
    if (directions == 0 || (mass.array() > 0.0).all()) {
        return mass;
    }

    // The scaled diagonal, direction by direction.
    const auto step = static_cast<Eigen::Index>(directions);
    Eigen::VectorXd scaled = Eigen::VectorXd::Zero(n);
    for (Eigen::Index d = 0; d < step; ++d) {
        double total = 0.0;
        double trace = 0.0;
        for (Eigen::Index i = d; i < n; i += step) {
            total += mass[i];
            trace += consistent(i, i);
        }
        if (trace > 0.0) {
            const double factor = total / trace;
            for (Eigen::Index i = d; i < n; i += step) {
                scaled[i] = factor * consistent(i, i);
            }
        }
    }
    return scaled;
}

} // namespace detail

/// True when the form gives a diagonal mass matrix, that is, for row_sum and nodal.
///
/// \param policy  the form
[[nodiscard]] inline constexpr bool is_lumped(Lumping policy) noexcept
{
    return policy == Lumping::row_sum || policy == Lumping::nodal;
}

} // namespace fall_n::elem
