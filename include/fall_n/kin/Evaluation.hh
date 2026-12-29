// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Kinematic state of a continuum formulation at one integration point, kin::Evaluation, the
/// result of evaluate(): the strain–displacement matrix B, the point strain, F, det F and R.
/// Strain vectors use engineering shear in the Voigt order (11, 22, 33, 23, 13, 12)
/// [bathe2014_FiniteElementProcedures].

#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/math/Embeddable.hh>
#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>

namespace fall_n::kin {

/// Kinematic state of a formulation at one integration point, the result of evaluate().
///
/// Each formulation fills the members with its own measures:
///  - SmallStrain: B = B₀ from ∂N/∂X, strain ε = B₀ u_e, F = I, det F = 1.
///  - TotalLagrangian: B = B(F) with δE = B(F) δu, strain E = ½(FᵀF − I), F and det F.
///  - UpdatedLagrangian: B = B_x from ∂N/∂x, strain e = ½(I − b⁻¹) (Almansi), F and det F.
///  - Corotational: B = B_R from R ∂N/∂X, strain ε̂ = sym(RᵀF) − I, F, det F and R.
/// The strain is an engineering-shear Voigt vector, {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂} with γ = 2ε in
/// 3D, {ε₁₁, ε₂₂, γ₁₂} in 2D and {ε₁₁} in 1D. The rows of B follow the same order. The columns of
/// B follow u_e node by node: entry I·dim + a holds component a of node I (zero-based I, a).
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
struct Evaluation {
    /// Number N = voigt_size<dim>() of Voigt components (1, 3 or 6), the number of rows of B.
    static constexpr std::size_t num_components = fall_n::math::voigt_size<dim>();

    /// Eigen type of B, N rows and a run-time number ndof · num_nodes of columns.
    using b_matrix_type = Eigen::Matrix<double, static_cast<int>(num_components), Eigen::Dynamic>;
    /// Eigen column vector with N Voigt components.
    using voigt_type = Eigen::Vector<double, static_cast<int>(num_components)>;

    /// Strain–displacement matrix of the formulation [1/L]: B₀, B(F), B_x or B_R (see above).
    /// Empty in the result of an evaluate_strain (kin::NodewiseFormulation).
    b_matrix_type B;
    /// Strain of the formulation [-] in engineering Voigt form: ε, E, e or ε̂ (see above).
    voigt_type strain;
    /// Deformation gradient F = I + ∂u/∂X [-]. SmallStrain sets F = I whatever u_e is.
    fall_n::math::Tensor2<dim> F;
    /// Rotation R of F = RU [-], set by the corotational formulation; the others leave R = I.
    fall_n::math::Tensor2<dim> rotation = fall_n::math::Tensor2<dim>::identity();
    /// det F, the ratio dv/dV of current to reference volume [-]. SmallStrain sets 1.
    double detF{1.0};
};

} // namespace fall_n::kin
