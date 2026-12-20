// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// In-plane Jacobian kin::shell::in_plane_jacobian of the surface map of a flat shell element, in
/// the axes of the element frame, shared by the assumed transverse shear interpolations (MITC)
/// and the corotational shell [bathe2014_FiniteElementProcedures].

#include <array>

#include <Eigen/Dense>

#include <fall_n/mesh/Cell.hh>

namespace fall_n::kin::shell {

/// In-plane Jacobian j = [e₁ e₂]ᵀ J of the surface map at (ξ, η), in the axes of the frame R.
///
/// j(i, a) = e_i · ∂x/∂ξ_a: rows are the local Cartesian axes e₁, e₂ (rows 0 and 1 of R) and
/// columns are the natural directions ξ, η. With the rotations β = (θ₂, −θ₁) of the
/// Mindlin–Reissner director, the covariant transverse shear strain along ξ_a (engineering
/// component, twice the tensor component) reads
///   e_a3 = ∂u₃/∂ξ_a + β · ∂x/∂ξ_a = ∂u₃/∂ξ_a + j(0,a) θ₂ − j(1,a) θ₁
/// and the local Cartesian strains are [γ₁₃, γ₂₃]ᵀ = j⁻ᵀ [e_ξ3, e_η3]ᵀ. The component of ∂x/∂ξ_a
/// along e₃ is discarded, so a warped element enters through its projection on the e₁–e₂ plane.
///
/// \param geometry  surface cell (tdim 2 in 3D). Non-owning, not null (not checked)
/// \param R         element frame, rows e₁, e₂, e₃ in global components [-]
/// \param xi        natural coordinate ξ of the point [-]
/// \param eta       natural coordinate η of the point [-]
/// \return j [L], with det j > 0 when e₃ has the orientation of ∂x/∂ξ × ∂x/∂η
inline Eigen::Matrix2d
in_plane_jacobian(fall_n::mesh::Cell<3>* geometry, const Eigen::Matrix3d& R, double xi, double eta)
{
    const std::array<double, 2> pt = {xi, eta};
    auto J = geometry->jacobian(pt); // 3×2

    Eigen::Matrix<double, 2, 3> T_proj;
    T_proj.row(0) = R.row(0); // e₁
    T_proj.row(1) = R.row(1); // e₂
    return T_proj * J;        // 2×2 in-plane Jacobian
}

} // namespace fall_n::kin::shell
