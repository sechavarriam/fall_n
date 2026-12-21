// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Assumed transverse shear interpolation (MITC, mixed interpolation of tensorial components) of
/// the 4-node flat Mindlin–Reissner shell element elem::MITC4, kin::shell::MITC4Shear
/// (Dvorkin and Bathe 1984, Bathe and Dvorkin 1986) [bathe2014_FiniteElementProcedures]. Only the
/// transverse shear strains are assumed.

#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/mesh/Cell.hh>
#include <fall_n/kin/shell/jacobian.hh>

namespace fall_n::kin::shell {

/// Assumed transverse shear of the 4-node MITC4 shell, tied at the four edge midpoints.
///
/// The covariant shear strains e_ξ3 and e_η3 (defined at in_plane_jacobian) are evaluated from
/// the displacement interpolation at the tying points and interpolated linearly across the
/// element (Dvorkin and Bathe 1984, Bathe and Dvorkin 1986) [bathe2014_FiniteElementProcedures]:
///   tying points  A = (0, −1), B = (0, +1) for e_ξ3 and C = (−1, 0), D = (+1, 0) for e_η3
///   e_ξ3(ξ, η) = ½(1 − η) e_ξ3(A) + ½(1 + η) e_ξ3(B)
///   e_η3(ξ, η) = ½(1 − ξ) e_η3(C) + ½(1 + ξ) e_η3(D)
/// e_ξ3 is constant along ξ and e_η3 along η, which removes the transverse shear locking of the
/// bilinear element. The local Cartesian strains are [γ₁₃, γ₂₃]ᵀ = j⁻ᵀ(ξ, η) [e_ξ3, e_η3]ᵀ, with
/// j at the evaluation point.
/// Deviation from Dvorkin and Bathe (1984): they evaluate the covariant strains with the base
/// vectors of a degenerated three-dimensional shell. Here the element is flat in the plane of
/// the frame R, so the tangents ∂x/∂ξ_a enter through their projection on e₁ and e₂ and the
/// rotations are the local θ₁, θ₂.
///
/// \ingroup shear_policies
struct MITC4Shear {

    /// Number of element nodes, in tensor-product order (−1,−1), (+1,−1), (−1,+1), (+1,+1).
    static constexpr std::size_t num_nodes = 4;

    /// Shape functions, natural derivatives and in-plane Jacobian of the 4-node element at a point.
    struct Sample {
        ///@{
        /// Natural coordinates ξ, η of the point [-].
        double xi, eta;
        ///@}
        /// Bilinear shape functions N_I at the point, tensor-product node order [-].
        std::array<double, 4> N;
        ///@{
        /// Natural derivatives ∂N_I/∂ξ and ∂N_I/∂η at the point [-].
        std::array<double, 4> dN_dxi, dN_deta;
        ///@}
        /// In-plane Jacobian j at the point (see in_plane_jacobian) [L].
        Eigen::Matrix2d j;
    };

    /// Evaluates a Sample at the tying point (ξ_t, η_t).
    ///
    /// N and its natural derivatives are the closed-form bilinear functions in tensor-product
    /// node order. j comes from the geometry, so the two agree only when the cell numbers its
    /// nodes in that order.
    ///
    /// \param xi_t      natural coordinate ξ of the tying point [-]
    /// \param eta_t     natural coordinate η of the tying point [-]
    /// \param geometry  4-node surface cell. Non-owning, not null (not checked)
    /// \param R         element frame, rows e₁, e₂, e₃ in global components [-]
    /// \return the Sample at (ξ_t, η_t)
    /// \pre  the cell has 4 nodes in tensor-product order (not checked)
    static Sample make_sample(double xi_t,
                              double eta_t,
                              fall_n::mesh::Cell<3>* geometry,
                              const Eigen::Matrix3d& R)
    {
        Sample td;
        td.xi = xi_t;
        td.eta = eta_t;

        td.N[0] = 0.25 * (1 - xi_t) * (1 - eta_t);
        td.N[1] = 0.25 * (1 + xi_t) * (1 - eta_t);
        td.N[2] = 0.25 * (1 - xi_t) * (1 + eta_t);
        td.N[3] = 0.25 * (1 + xi_t) * (1 + eta_t);

        td.dN_dxi[0] = -0.25 * (1 - eta_t);
        td.dN_dxi[1] = 0.25 * (1 - eta_t);
        td.dN_dxi[2] = -0.25 * (1 + eta_t);
        td.dN_dxi[3] = 0.25 * (1 + eta_t);

        td.dN_deta[0] = -0.25 * (1 - xi_t);
        td.dN_deta[1] = -0.25 * (1 + xi_t);
        td.dN_deta[2] = 0.25 * (1 - xi_t);
        td.dN_deta[3] = 0.25 * (1 + xi_t);

        td.j = in_plane_jacobian(geometry, R, xi_t, eta_t);
        return td;
    }

    /// Fills B_shear with the MITC4 assumed transverse shear rows at (ξ, η).
    ///
    /// Row 0 gives γ₁₃ and row 1 gives γ₂₃, the engineering transverse shear strains in the local
    /// axes e₁, e₂ of R, as linear functions of the element DOFs in the frame R. For node I the
    /// columns c + 2, c + 3 and c + 4, with c = I·dofs_per_node, hold the coefficients of u₃, θ₁
    /// and θ₂. Every other column is zero.
    ///
    /// \tparam TotalDofs  number of columns of B_shear, at least 4·dofs_per_node
    /// \param xi             natural coordinate ξ of the evaluation point [-]
    /// \param eta            natural coordinate η of the evaluation point [-]
    /// \param geometry       4-node surface cell in tensor-product node order (not checked).
    ///                       Non-owning, not null (not checked)
    /// \param R              element frame, rows e₁, e₂, e₃ in global components [-]
    /// \param dofs_per_node  DOFs per node in the element vector, at least 5 (not checked)
    /// \param[out] B_shear   2 × TotalDofs rows (γ₁₃, γ₂₃). Columns of u₃ in [1/L], columns of
    ///                       θ₁ and θ₂ in [-]
    /// \pre  j(ξ, η) is invertible (not checked)
    template <int TotalDofs>
    static void compute_assumed_shear(double xi,
                                      double eta,
                                      fall_n::mesh::Cell<3>* geometry,
                                      const Eigen::Matrix3d& R,
                                      std::size_t dofs_per_node,
                                      Eigen::Matrix<double, 2, TotalDofs>& B_shear)
    {
        B_shear.setZero();

        auto A = make_sample(0.0, -1.0, geometry, R);
        auto Bp = make_sample(0.0, 1.0, geometry, R);
        auto C = make_sample(-1.0, 0.0, geometry, R);
        auto D = make_sample(1.0, 0.0, geometry, R);

        const double fA = 0.5 * (1.0 - eta);
        const double fB = 0.5 * (1.0 + eta);
        const double fC = 0.5 * (1.0 - xi);
        const double fD = 0.5 * (1.0 + xi);

        // Interpolated covariant shear rows (e_ξ3, e_η3)
        Eigen::Matrix<double, 2, TotalDofs> B_cov = Eigen::Matrix<double, 2, TotalDofs>::Zero();

        for (std::size_t I = 0; I < num_nodes; ++I) {
            const auto c = I * dofs_per_node;

            // e_ξ3 row (from A and B), uses column 0 of j (∂x/∂ξ)
            B_cov(0, c + 2) += fA * A.dN_dxi[I] + fB * Bp.dN_dxi[I];
            B_cov(0, c + 3) += fA * (-A.j(1, 0)) * A.N[I] + fB * (-Bp.j(1, 0)) * Bp.N[I];
            B_cov(0, c + 4) += fA * (A.j(0, 0)) * A.N[I] + fB * (Bp.j(0, 0)) * Bp.N[I];

            // e_η3 row (from C and D), uses column 1 of j (∂x/∂η)
            B_cov(1, c + 2) += fC * C.dN_deta[I] + fD * D.dN_deta[I];
            B_cov(1, c + 3) += fC * (-C.j(1, 1)) * C.N[I] + fD * (-D.j(1, 1)) * D.N[I];
            B_cov(1, c + 4) += fC * (C.j(0, 1)) * C.N[I] + fD * (D.j(0, 1)) * D.N[I];
        }

        // Transform covariant → local Cartesian
        Eigen::Matrix2d j_eval = in_plane_jacobian(geometry, R, xi, eta);
        Eigen::Matrix2d j_inv_T = j_eval.inverse().transpose();

        B_shear = j_inv_T * B_cov;
    }
};

} // namespace fall_n::kin::shell
