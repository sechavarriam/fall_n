// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Assumed transverse shear interpolation (MITC, mixed interpolation of tensorial components) of
/// the 9-node flat Mindlin–Reissner shell element elem::MITC9, kin::shell::MITC9Shear (after
/// Bucalem and Bathe 1993) [bathe2014_FiniteElementProcedures]. Only the transverse shear strains
/// are assumed.

#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/mesh/Cell.hh>
#include <fall_n/kin/shell/jacobian.hh>

namespace fall_n::kin::shell {

/// Assumed transverse shear of the 9-node MITC9 shell, linear × quadratic on six tying points.
///
/// Each covariant shear strain (defined at in_plane_jacobian) is tied at six points and
/// interpolated linearly along its own natural direction and quadratically across it, after
/// the MITC9 element of Bucalem and Bathe (1993) [bathe2014_FiniteElementProcedures]. With
/// a = 1/√3 the tying points and interpolations of this implementation are
///   e_ξ3(ξ, η) = Σ_k Σ_m ℓ_k(ξ) L_m(η) e_ξ3(ξ_k, η_m),  ξ_k = ±a,  η_m = −1, 0, +1
///   e_η3(ξ, η) = Σ_k Σ_m L_m(ξ) ℓ_k(η) e_η3(ξ_m, η_k),  ξ_m = −1, 0, +1,  η_k = ±a
/// where ℓ_k is the linear Lagrange basis on {−a, +a} (la_neg, la_pos) and L_m the quadratic
/// Lagrange basis on {−1, 0, +1} (L0, L1, L2). The local Cartesian strains are
/// [γ₁₃, γ₂₃]ᵀ = j⁻ᵀ(ξ, η) [e_ξ3, e_η3]ᵀ. The strains at the tying points use the shape functions
/// of the cell, so any node order of the 9-node cell is accepted.
/// Deviation from Bucalem and Bathe (1993): they also assume the in-plane covariant strains,
/// which elem::Shell takes from the displacement interpolation, and they work with the
/// three-dimensional geometry of a curved shell, where this element projects the tangents on the
/// plane of the single frame R (see MITC4Shear).
///
/// \ingroup shear_policies
struct MITC9Shear {

    /// Number of element nodes.
    static constexpr std::size_t n_nodes = 9;

    /// Quadratic Lagrange basis function of the node s = −1 on {−1, 0, +1} [-].
    static constexpr double L0(double s) { return 0.5 * s * (s - 1.0); }
    /// Quadratic Lagrange basis function of the node s = 0 on {−1, 0, +1} [-].
    static constexpr double L1(double s) { return 1.0 - s * s; }
    /// Quadratic Lagrange basis function of the node s = +1 on {−1, 0, +1} [-].
    static constexpr double L2(double s) { return 0.5 * s * (s + 1.0); }

    /// Linear Lagrange basis function of the point s = −a on {−a, +a} [-].
    static constexpr double la_neg(double s, double a) { return 0.5 * (1.0 - s / a); }
    /// Linear Lagrange basis function of the point s = +a on {−a, +a} [-].
    static constexpr double la_pos(double s, double a) { return 0.5 * (1.0 + s / a); }

    /// Derivative dL0/ds [-]. compute_assumed_shear does not use it.
    static constexpr double dL0(double s) { return s - 0.5; }
    /// Derivative dL1/ds [-]. compute_assumed_shear does not use it.
    static constexpr double dL1(double s) { return -2.0 * s; }
    /// Derivative dL2/ds [-]. compute_assumed_shear does not use it.
    static constexpr double dL2(double s) { return s + 0.5; }

    /// Fills B_shear with the MITC9 assumed transverse shear rows at (ξ, η).
    ///
    /// Row 0 gives γ₁₃ and row 1 gives γ₂₃, the engineering transverse shear strains in the local
    /// axes e₁, e₂ of R, as linear functions of the element DOFs in the frame R. For node I the
    /// columns c + 2, c + 3 and c + 4, with c = I·dofs_per_node, hold the coefficients of u₃, θ₁
    /// and θ₂. Every other column is zero. A tying point whose interpolation weight is below
    /// 1e-15 in magnitude is skipped. The weights are products of Lagrange basis values of order
    /// one, so a skipped term is below rounding.
    ///
    /// \tparam TotalDofs  number of columns of B_shear, at least 9·dofs_per_node
    /// \param xi             natural coordinate ξ of the evaluation point [-]
    /// \param eta            natural coordinate η of the evaluation point [-]
    /// \param geometry       9-node surface cell. Non-owning, not null (not checked)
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

        static constexpr double a = 0.577350269189626; // 1/√3

        // ── e_ξ3 component: 6 tying points on lines ξ = ±a ──
        //
        // Tying points: (ξ_t, η_t) with η_t ∈ {-1, 0, +1} and ξ_t ∈ {-a, +a}
        //
        // Interpolation:
        //   e_ξ3(ξ,η) = Σ_{j=0}^{2} Σ_{k=0}^{1} L_j(η) · ℓ_k(ξ) · e_ξ3(ξ_k, η_j)
        //
        // where L_j is the quadratic Lagrange basis in η on the points −1, 0, +1
        // and ℓ_k the linear Lagrange basis in ξ on the points ±a

        struct TyPt {
            double xi, eta;
        };

        // 6 tying points for e_ξ3
        constexpr std::array<TyPt, 6> tp_xi3 = {
            {{-a, -1.0}, {-a, 0.0}, {-a, 1.0}, {a, -1.0}, {a, 0.0}, {a, 1.0}}};

        // 6 tying points for e_η3
        constexpr std::array<TyPt, 6> tp_eta3 = {
            {{-1.0, -a}, {0.0, -a}, {1.0, -a}, {-1.0, a}, {0.0, a}, {1.0, a}}};

        // Interpolation weights for e_ξ3 at (xi, eta), indexed like tp_xi3:
        // [xi_idx * 3 + eta_idx] with xi_idx ∈ {0,1} (ξ = ∓a) and eta_idx ∈ {0,1,2}.
        std::array<double, 6> w_xi3;
        {
            double Le[3] = {L0(eta), L1(eta), L2(eta)};
            double lx[2] = {la_neg(xi, a), la_pos(xi, a)};
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 2; ++k)
                    w_xi3[k * 3 + j] = Le[j] * lx[k];
        }

        // Interpolation weights for e_η3 at (xi, eta), indexed like tp_eta3:
        // [eta_idx * 3 + xi_idx] with eta_idx ∈ {0,1} (η = ∓a) and xi_idx ∈ {0,1,2}.
        std::array<double, 6> w_eta3;
        {
            double Lx[3] = {L0(xi), L1(xi), L2(xi)};
            double le[2] = {la_neg(eta, a), la_pos(eta, a)};
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 2; ++k)
                    w_eta3[k * 3 + j] = Lx[j] * le[k];
        }

        // Covariant shear rows by tying-point interpolation
        Eigen::Matrix<double, 2, TotalDofs> B_cov = Eigen::Matrix<double, 2, TotalDofs>::Zero();

        // ── e_ξ3 assembly ──
        for (std::size_t t = 0; t < 6; ++t) {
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

                // e_ξ3 at the tying point, contribution of node I:
                //   ∂N_I/∂ξ · u₃I + N_I · (j(0,0)·θ₂I − j(1,0)·θ₁I)
                B_cov(0, c + 2) += w * dN_dxi_I;
                B_cov(0, c + 3) += w * (-j_t(1, 0)) * N_I;
                B_cov(0, c + 4) += w * (j_t(0, 0)) * N_I;
            }
        }

        // ── e_η3 assembly ──
        for (std::size_t t = 0; t < 6; ++t) {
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
