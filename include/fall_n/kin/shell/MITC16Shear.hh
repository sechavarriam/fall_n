// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Assumed transverse shear interpolation (MITC, mixed interpolation of tensorial components) of
/// the 16-node flat Mindlin–Reissner shell element elem::MITC16, kin::shell::MITC16Shear
/// (after Bucalem and Bathe 1993) [bathe2014_FiniteElementProcedures]. Only the transverse shear
/// strains are assumed.

#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/mesh/Cell.hh>
#include <fall_n/kin/shell/jacobian.hh>

namespace fall_n::kin::shell {

/// Assumed transverse shear of the 16-node MITC16 shell, quadratic × cubic on twelve tying points.
///
/// Each covariant shear strain (defined at in_plane_jacobian) is tied at twelve points and
/// interpolated quadratically along its own natural direction and cubically across it, after
/// the MITC16 element of Bucalem and Bathe (1993) [bathe2014_FiniteElementProcedures]. The tying
/// points are the 3-point Gauss positions along the component's direction and the 4-point Gauss
/// positions across it, as in Fig. 8.10 of Chapelle and Bathe, The Finite Element Analysis of
/// Shells – Fundamentals (2011). With b = √(3/5), g₁ = √((3 − 2√(6/5))/7) ≈ 0.33998 and
/// g₂ = √((3 + 2√(6/5))/7) ≈ 0.86114,
///   e_ξ3(ξ, η) = Σ_k Σ_m Q_k(ξ) C_m(η) e_ξ3(ξ_k, η_m),  ξ_k = −b, 0, +b,  η_m = ±g₂, ±g₁
///   e_η3(ξ, η) = Σ_k Σ_m C_m(ξ) Q_k(η) e_η3(ξ_m, η_k),  ξ_m = ±g₂, ±g₁,  η_k = −b, 0, +b
/// where Q_k is the quadratic Lagrange basis on {−b, 0, +b} (Q0, Q1, Q2) and C_m the cubic
/// Lagrange basis on {−g₂, −g₁, +g₁, +g₂} (C0 to C3). The local Cartesian strains are
/// [γ₁₃, γ₂₃]ᵀ = j⁻ᵀ(ξ, η) [e_ξ3, e_η3]ᵀ. The strains at the tying points use the shape functions
/// of the cell, so any node order of the 16-node cell is accepted.
/// Deviation from Bucalem and Bathe (1993): they also assume the in-plane covariant strains,
/// which elem::Shell takes from the displacement interpolation, and they work with the
/// three-dimensional geometry of a curved shell, where this element projects the tangents on the
/// plane of the single frame R (see MITC4Shear).
///
/// \ingroup shear_policies
struct MITC16Shear {

    /// Number of element nodes.
    static constexpr std::size_t n_nodes = 16;

    ///@{
    /// 4-point Gauss–Legendre positions g₁ < g₂ on (0, 1): the cross-direction tying points ±g₁, ±g₂.
    static constexpr double g1 = 0.33998104358485626; // √((3 − 2√(6/5))/7)
    static constexpr double g2 = 0.86113631159405258; // √((3 + 2√(6/5))/7)
    ///@}

    /// Cubic Lagrange basis function of the point s = −g₂ on {−g₂, −g₁, +g₁, +g₂} [-].
    static constexpr double C0(double s)
    {
        return (s + g1) * (s - g1) * (s - g2) / ((-g2 + g1) * (-g2 - g1) * (-g2 - g2));
    }
    /// Cubic Lagrange basis function of the point s = −g₁ on {−g₂, −g₁, +g₁, +g₂} [-].
    static constexpr double C1(double s)
    {
        return (s + g2) * (s - g1) * (s - g2) / ((-g1 + g2) * (-g1 - g1) * (-g1 - g2));
    }
    /// Cubic Lagrange basis function of the point s = +g₁ on {−g₂, −g₁, +g₁, +g₂} [-].
    static constexpr double C2(double s)
    {
        return (s + g2) * (s + g1) * (s - g2) / ((g1 + g2) * (g1 + g1) * (g1 - g2));
    }
    /// Cubic Lagrange basis function of the point s = +g₂ on {−g₂, −g₁, +g₁, +g₂} [-].
    static constexpr double C3(double s)
    {
        return (s + g2) * (s + g1) * (s - g1) / ((g2 + g2) * (g2 + g1) * (g2 - g1));
    }

    /// Quadratic Lagrange basis function of the point s = −b on {−b, 0, +b} [-].
    static double Q0(double s, double b) { return s * (s - b) / (2.0 * b * b); }
    /// Quadratic Lagrange basis function of the point s = 0 on {−b, 0, +b} [-].
    static double Q1(double s, double b) { return -(s - b) * (s + b) / (b * b); }
    /// Quadratic Lagrange basis function of the point s = +b on {−b, 0, +b} [-].
    static double Q2(double s, double b) { return s * (s + b) / (2.0 * b * b); }

    /// Fills B_shear with the MITC16 assumed transverse shear rows at (ξ, η).
    ///
    /// Row 0 gives γ₁₃ and row 1 gives γ₂₃, the engineering transverse shear strains in the local
    /// axes e₁, e₂ of R, as linear functions of the element DOFs in the frame R. For node I the
    /// columns c + 2, c + 3 and c + 4, with c = I·dofs_per_node, hold the coefficients of u₃, θ₁
    /// and θ₂. Every other column is zero. A tying point whose interpolation weight is below
    /// 1e-15 in magnitude is skipped. The weights are products of Lagrange basis values of order
    /// one, so a skipped term is below rounding.
    ///
    /// \tparam TotalDofs  number of columns of B_shear, at least 16·dofs_per_node
    /// \param xi             natural coordinate ξ of the evaluation point [-]
    /// \param eta            natural coordinate η of the evaluation point [-]
    /// \param geometry       16-node surface cell. Non-owning, not null (not checked)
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

        static const double b = std::sqrt(3.0 / 5.0); // ≈ 0.7746

        // η positions of the cubic interpolation of e_ξ3: the 4-point Gauss positions
        static constexpr std::array<double, 4> eta_nodes = {-g2, -g1, g1, g2};
        // ξ positions of the cubic interpolation of e_η3: the 4-point Gauss positions
        static constexpr std::array<double, 4> xi_nodes = {-g2, -g1, g1, g2};

        struct TyPt {
            double xi, eta;
        };

        // ── 12 tying points for e_ξ3 ──
        // 3 ξ-lines × 4 η-points, index k * 4 + j
        std::array<TyPt, 12> tp_xi3;
        std::array<double, 3> xi_lines = {-b, 0.0, b};
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 4; ++j)
                tp_xi3[k * 4 + j] = {xi_lines[k], eta_nodes[j]};

        // 12 tying points for e_η3
        // 3 η-lines × 4 ξ-points, index k * 4 + j
        std::array<TyPt, 12> tp_eta3;
        std::array<double, 3> eta_lines = {-b, 0.0, b};
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 4; ++j)
                tp_eta3[k * 4 + j] = {xi_nodes[j], eta_lines[k]};

        // Interpolation weights for e_ξ3: quadratic in ξ × cubic in η
        std::array<double, 12> w_xi3;
        {
            double Qx[3] = {Q0(xi, b), Q1(xi, b), Q2(xi, b)};
            double Ce[4] = {C0(eta), C1(eta), C2(eta), C3(eta)};
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < 4; ++j)
                    w_xi3[k * 4 + j] = Qx[k] * Ce[j];
        }

        // Interpolation weights for e_η3: cubic in ξ × quadratic in η
        std::array<double, 12> w_eta3;
        {
            double Cx[4] = {C0(xi), C1(xi), C2(xi), C3(xi)};
            double Qe[3] = {Q0(eta, b), Q1(eta, b), Q2(eta, b)};
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < 4; ++j)
                    w_eta3[k * 4 + j] = Cx[j] * Qe[k];
        }

        // Covariant shear rows by tying-point interpolation
        Eigen::Matrix<double, 2, TotalDofs> B_cov = Eigen::Matrix<double, 2, TotalDofs>::Zero();

        // ── e_ξ3 assembly ──
        for (std::size_t t = 0; t < 12; ++t) {
            const double xi_t = tp_xi3[t].xi;
            const double eta_t = tp_xi3[t].eta;
            const double w = w_xi3[t];
            if (std::abs(w) < 1e-15)
                continue;

            const std::array<double, 2> pt = {xi_t, eta_t};
            Eigen::Matrix2d j_t = in_plane_jacobian(geometry, R, xi_t, eta_t);

            for (std::size_t I = 0; I < n_nodes; ++I) {
                const auto c = I * dofs_per_node;
                const double N_I = geometry->shape(I, pt);
                const double dN_dxi_I = geometry->shape_derivative(I, 0, pt);

                B_cov(0, c + 2) += w * dN_dxi_I;
                B_cov(0, c + 3) += w * (-j_t(1, 0)) * N_I;
                B_cov(0, c + 4) += w * (j_t(0, 0)) * N_I;
            }
        }

        // ── e_η3 assembly ──
        for (std::size_t t = 0; t < 12; ++t) {
            const double xi_t = tp_eta3[t].xi;
            const double eta_t = tp_eta3[t].eta;
            const double w = w_eta3[t];
            if (std::abs(w) < 1e-15)
                continue;

            const std::array<double, 2> pt = {xi_t, eta_t};
            Eigen::Matrix2d j_t = in_plane_jacobian(geometry, R, xi_t, eta_t);

            for (std::size_t I = 0; I < n_nodes; ++I) {
                const auto c = I * dofs_per_node;
                const double N_I = geometry->shape(I, pt);
                const double dN_deta_I = geometry->shape_derivative(I, 1, pt);

                B_cov(1, c + 2) += w * dN_deta_I;
                B_cov(1, c + 3) += w * (-j_t(1, 1)) * N_I;
                B_cov(1, c + 4) += w * (j_t(0, 1)) * N_I;
            }
        }

        // Transform covariant → local Cartesian
        Eigen::Matrix2d j_eval = in_plane_jacobian(geometry, R, xi, eta);
        Eigen::Matrix2d j_inv_T = j_eval.inverse().transpose();

        B_shear = j_inv_T * B_cov;
    }
};

} // namespace fall_n::kin::shell
