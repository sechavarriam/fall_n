// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Stress and tangent that a continuum element contracts with B at one integration point:
/// kin::assembly_stress_voigt and kin::assembly_tangent_matrix rotate the corotated stress and
/// tangent to the assembly frame and return those of the other formulations unchanged.

#include <concepts>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/math/Embeddable.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/Corotational.hh>

namespace fall_n::kin {

/// Stress that the element contracts with B: R σ̂ Rᵀ for the corotational formulation.
///
/// For the other formulations the material stress is already in the assembly frame and is
/// returned unchanged: σ for SmallStrain and UpdatedLagrangian, S for TotalLagrangian.
///
/// \tparam Policy   continuum formulation (not constrained)
/// \tparam dim      spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
/// \tparam Derived  Eigen expression type with voigt_size<dim>() entries
/// \param stress_voigt  material stress in tensor-shear Voigt form [F/L²], σ̂ when corotational
/// \param gp            point evaluation; only gp.rotation is read
/// \return              the assembly-frame stress in tensor-shear Voigt form [F/L²]
template <typename Policy, std::size_t dim, typename Derived>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>
assembly_stress_voigt(const Eigen::MatrixBase<Derived>& stress_voigt, const Evaluation<dim>& gp)
{
    if constexpr (std::same_as<Policy, detail::Corotational>) {
        return detail::Corotational::rotate_stress<dim>(stress_voigt, gp.rotation);
    } else {
        return stress_voigt;
    }
}

// Doxygen 1.9 reads the two casts in the template arguments of the return type as an
// initializer and reports the function as undeclared, so the reference leaves it out.
/// \cond

/// Tangent that the element places between Bᵀ and B: T_σ D̂ T_ε for the corotational formulation.
///
/// For the other formulations the material tangent is returned unchanged: D for SmallStrain,
/// ∂S/∂E for TotalLagrangian and 𝕔 for UpdatedLagrangian.
///
/// \tparam Policy   continuum formulation (not constrained)
/// \tparam dim      spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
/// \tparam Derived  Eigen expression type of an N × N matrix, N = voigt_size<dim>()
/// \param tangent_matrix  material tangent, engineering strain to tensor stress [F/L²]
/// \param gp              point evaluation; only gp.rotation is read
/// \return                the assembly-frame tangent, N × N [F/L²]
template <typename Policy, std::size_t dim, typename Derived>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline Eigen::Matrix<double,
                                   static_cast<int>(fall_n::math::voigt_size<dim>()),
                                   static_cast<int>(fall_n::math::voigt_size<dim>())>
assembly_tangent_matrix(const Eigen::MatrixBase<Derived>& tangent_matrix, const Evaluation<dim>& gp)
{
    if constexpr (std::same_as<Policy, detail::Corotational>) {
        return detail::Corotational::rotate_tangent<dim>(tangent_matrix, gp.rotation);
    } else {
        return tangent_matrix;
    }
}

/// \endcond

} // namespace fall_n::kin
