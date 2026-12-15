#ifndef FALL_N_MITC_SHELL_POLICY_HH
#define FALL_N_MITC_SHELL_POLICY_HH

/// \file
/// Assumed transverse shear interpolations (MITC, mixed interpolation of tensorial components)
/// of the flat Mindlin–Reissner shell element MITCShellElement: kin::shell::MITC4Shear (4 nodes,
/// Dvorkin and Bathe 1984, Bathe and Dvorkin 1986), MITC9Shear and MITC16Shear (9 and 16 nodes,
/// after Bucalem and Bathe 1993), and the in-plane Jacobian kin::shell::in_plane_jacobian that
/// they share [bathe2014_FiniteElementProcedures]. Only the transverse shear strains are assumed.

#include <array>
#include <cstddef>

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
inline Eigen::Matrix2d in_plane_jacobian(
    fall_n::mesh::Cell<3>* geometry,
    const Eigen::Matrix3d& R,
    double xi, double eta)
{
    const std::array<double, 2> pt = {xi, eta};
    auto J = geometry->jacobian(pt); // 3×2

    Eigen::Matrix<double, 2, 3> Tproj;
    Tproj.row(0) = R.row(0); // e₁
    Tproj.row(1) = R.row(1); // e₂
    return Tproj * J;         // 2×2 in-plane Jacobian
}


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
struct MITC4Shear {

    /// Number of element nodes, in tensor-product order (−1,−1), (+1,−1), (−1,+1), (+1,+1).
    static constexpr std::size_t num_nodes = 4;

    /// Shape functions, natural derivatives and in-plane Jacobian of the 4-node element at a point.
    struct Sample {
        /// Natural coordinates ξ, η of the point [-].
        double xi, eta;
        /// Bilinear shape functions N_I at the point, tensor-product node order [-].
        std::array<double, 4> N;
        /// Natural derivatives ∂N_I/∂ξ and ∂N_I/∂η at the point [-].
        std::array<double, 4> dN_dxi, dN_deta;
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
    static Sample make_sample(
        double xi_t, double eta_t,
        fall_n::mesh::Cell<3>* geometry,
        const Eigen::Matrix3d& R)
    {
        Sample td;
        td.xi = xi_t;  td.eta = eta_t;

        td.N[0] = 0.25*(1-xi_t)*(1-eta_t);
        td.N[1] = 0.25*(1+xi_t)*(1-eta_t);
        td.N[2] = 0.25*(1-xi_t)*(1+eta_t);
        td.N[3] = 0.25*(1+xi_t)*(1+eta_t);

        td.dN_dxi[0]  = -0.25*(1-eta_t);
        td.dN_dxi[1]  =  0.25*(1-eta_t);
        td.dN_dxi[2]  = -0.25*(1+eta_t);
        td.dN_dxi[3]  =  0.25*(1+eta_t);

        td.dN_deta[0] = -0.25*(1-xi_t);
        td.dN_deta[1] = -0.25*(1+xi_t);
        td.dN_deta[2] =  0.25*(1-xi_t);
        td.dN_deta[3] =  0.25*(1+xi_t);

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
    static void compute_assumed_shear(
        double xi, double eta,
        fall_n::mesh::Cell<3>* geometry,
        const Eigen::Matrix3d& R,
        std::size_t dofs_per_node,
        Eigen::Matrix<double, 2, TotalDofs>& B_shear)
    {
        B_shear.setZero();

        auto A  = make_sample( 0.0, -1.0, geometry, R);
        auto Bp = make_sample( 0.0,  1.0, geometry, R);
        auto C  = make_sample(-1.0,  0.0, geometry, R);
        auto D  = make_sample( 1.0,  0.0, geometry, R);

        const double fA = 0.5 * (1.0 - eta);
        const double fB = 0.5 * (1.0 + eta);
        const double fC = 0.5 * (1.0 - xi);
        const double fD = 0.5 * (1.0 + xi);

        // Interpolated covariant shear rows (e_ξ3, e_η3)
        Eigen::Matrix<double, 2, TotalDofs> B_cov =
            Eigen::Matrix<double, 2, TotalDofs>::Zero();

        for (std::size_t I = 0; I < num_nodes; ++I) {
            const auto c = I * dofs_per_node;

            // e_ξ3 row (from A and B), uses column 0 of j (∂x/∂ξ)
            B_cov(0, c + 2) += fA * A.dN_dxi[I]               + fB * Bp.dN_dxi[I];
            B_cov(0, c + 3) += fA * (-A.j(1,0)) * A.N[I]      + fB * (-Bp.j(1,0)) * Bp.N[I];
            B_cov(0, c + 4) += fA * ( A.j(0,0)) * A.N[I]      + fB * ( Bp.j(0,0)) * Bp.N[I];

            // e_η3 row (from C and D), uses column 1 of j (∂x/∂η)
            B_cov(1, c + 2) += fC * C.dN_deta[I]               + fD * D.dN_deta[I];
            B_cov(1, c + 3) += fC * (-C.j(1,1)) * C.N[I]      + fD * (-D.j(1,1)) * D.N[I];
            B_cov(1, c + 4) += fC * ( C.j(0,1)) * C.N[I]      + fD * ( D.j(0,1)) * D.N[I];
        }

        // Transform covariant → local Cartesian
        Eigen::Matrix2d j_eval = in_plane_jacobian(geometry, R, xi, eta);
        Eigen::Matrix2d j_inv_T = j_eval.inverse().transpose();

        B_shear = j_inv_T * B_cov;
    }
};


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
/// which MITCShellElement takes from the displacement interpolation, and they work with the
/// three-dimensional geometry of a curved shell, where this element projects the tangents on the
/// plane of the single frame R (see MITC4Shear).
struct MITC9Shear {

    /// Number of element nodes.
    static constexpr std::size_t n_nodes = 9;

    /// Quadratic Lagrange basis function of the node s = −1 on {−1, 0, +1} [-].
    static constexpr double L0(double s) { return  0.5 * s * (s - 1.0); }
    /// Quadratic Lagrange basis function of the node s = 0 on {−1, 0, +1} [-].
    static constexpr double L1(double s) { return  1.0 - s * s; }
    /// Quadratic Lagrange basis function of the node s = +1 on {−1, 0, +1} [-].
    static constexpr double L2(double s) { return  0.5 * s * (s + 1.0); }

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
    static void compute_assumed_shear(
        double xi, double eta,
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

        struct TyPt { double xi, eta; };

        // 6 tying points for e_ξ3
        constexpr std::array<TyPt, 6> tp_xi3 = {{
            {-a, -1.0}, {-a, 0.0}, {-a, 1.0},
            { a, -1.0}, { a, 0.0}, { a, 1.0}
        }};

        // 6 tying points for e_η3
        constexpr std::array<TyPt, 6> tp_eta3 = {{
            {-1.0, -a}, {0.0, -a}, {1.0, -a},
            {-1.0,  a}, {0.0,  a}, {1.0,  a}
        }};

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
        Eigen::Matrix<double, 2, TotalDofs> B_cov =
            Eigen::Matrix<double, 2, TotalDofs>::Zero();

        // ── e_ξ3 assembly ──
        for (std::size_t t = 0; t < 6; ++t) {
            const double xi_t = tp_xi3[t].xi;
            const double eta_t = tp_xi3[t].eta;
            const double w = w_xi3[t];
            if (std::abs(w) < 1e-15) continue;

            const std::array<double, 2> pt = {xi_t, eta_t};
            Eigen::Matrix2d j_t = in_plane_jacobian(geometry, R, xi_t, eta_t);

            for (std::size_t I = 0; I < n_nodes; ++I) {
                const auto c = I * dofs_per_node;
                const double N_I = geometry->shape(I, pt);
                const double dN_dxi_I = geometry->shape_derivative(I, 0, pt);

                // e_ξ3 at the tying point, contribution of node I:
                //   ∂N_I/∂ξ · u₃I + N_I · (j(0,0)·θ₂I − j(1,0)·θ₁I)
                B_cov(0, c + 2) += w * dN_dxi_I;
                B_cov(0, c + 3) += w * (-j_t(1,0)) * N_I;
                B_cov(0, c + 4) += w * ( j_t(0,0)) * N_I;
            }
        }

        // ── e_η3 assembly ──
        for (std::size_t t = 0; t < 6; ++t) {
            const double xi_t = tp_eta3[t].xi;
            const double eta_t = tp_eta3[t].eta;
            const double w = w_eta3[t];
            if (std::abs(w) < 1e-15) continue;

            const std::array<double, 2> pt = {xi_t, eta_t};
            Eigen::Matrix2d j_t = in_plane_jacobian(geometry, R, xi_t, eta_t);

            for (std::size_t I = 0; I < n_nodes; ++I) {
                const auto c = I * dofs_per_node;
                const double N_I = geometry->shape(I, pt);
                const double dN_deta_I = geometry->shape_derivative(I, 1, pt);

                B_cov(1, c + 2) += w * dN_deta_I;
                B_cov(1, c + 3) += w * (-j_t(1,1)) * N_I;
                B_cov(1, c + 4) += w * ( j_t(0,1)) * N_I;
            }
        }

        // Transform covariant → local Cartesian
        Eigen::Matrix2d j_eval = in_plane_jacobian(geometry, R, xi, eta);
        Eigen::Matrix2d j_inv_T = j_eval.inverse().transpose();

        B_shear = j_inv_T * B_cov;
    }
};


/// Assumed transverse shear of the 16-node MITC16 shell, quadratic × cubic on twelve tying points.
///
/// Each covariant shear strain (defined at in_plane_jacobian) is tied at twelve points and
/// interpolated quadratically along its own natural direction and cubically across it, after
/// the MITC16 element of Bucalem and Bathe (1993) [bathe2014_FiniteElementProcedures]. With
/// b = √(3/5) the tying points and interpolations of this implementation are
///   e_ξ3(ξ, η) = Σ_k Σ_m Q_k(ξ) C_m(η) e_ξ3(ξ_k, η_m),  ξ_k = −b, 0, +b,  η_m = ±1, ±1/3
///   e_η3(ξ, η) = Σ_k Σ_m C_m(ξ) Q_k(η) e_η3(ξ_m, η_k),  ξ_m = ±1, ±1/3,  η_k = −b, 0, +b
/// where Q_k is the quadratic Lagrange basis on {−b, 0, +b} (Q0, Q1, Q2) and C_m the cubic
/// Lagrange basis on {−1, −1/3, +1/3, +1} (C0 to C3). The local Cartesian strains are
/// [γ₁₃, γ₂₃]ᵀ = j⁻ᵀ(ξ, η) [e_ξ3, e_η3]ᵀ. The strains at the tying points use the shape functions
/// of the cell, so any node order of the 16-node cell is accepted.
/// Deviation from Bucalem and Bathe (1993): they also assume the in-plane covariant strains,
/// which MITCShellElement takes from the displacement interpolation, and they work with the
/// three-dimensional geometry of a curved shell, where this element projects the tangents on the
/// plane of the single frame R (see MITC4Shear).
struct MITC16Shear {

    /// Number of element nodes.
    static constexpr std::size_t n_nodes = 16;

    /// Cubic Lagrange basis function of the node s = −1 on {−1, −1/3, +1/3, +1} [-].
    static constexpr double C0(double s) {
        return -9.0/16.0 * (s + 1.0/3.0) * (s - 1.0/3.0) * (s - 1.0);
    }
    /// Cubic Lagrange basis function of the node s = −1/3 on {−1, −1/3, +1/3, +1} [-].
    static constexpr double C1(double s) {
        return 27.0/16.0 * (s + 1.0) * (s - 1.0/3.0) * (s - 1.0);
    }
    /// Cubic Lagrange basis function of the node s = +1/3 on {−1, −1/3, +1/3, +1} [-].
    static constexpr double C2(double s) {
        return -27.0/16.0 * (s + 1.0) * (s + 1.0/3.0) * (s - 1.0);
    }
    /// Cubic Lagrange basis function of the node s = +1 on {−1, −1/3, +1/3, +1} [-].
    static constexpr double C3(double s) {
        return 9.0/16.0 * (s + 1.0) * (s + 1.0/3.0) * (s - 1.0/3.0);
    }

    /// Quadratic Lagrange basis function of the point s = −b on {−b, 0, +b} [-].
    static double Q0(double s, double b) {
        return  s * (s - b) / (2.0 * b * b);
    }
    /// Quadratic Lagrange basis function of the point s = 0 on {−b, 0, +b} [-].
    static double Q1(double s, double b) {
        return -(s - b) * (s + b) / (b * b);
    }
    /// Quadratic Lagrange basis function of the point s = +b on {−b, 0, +b} [-].
    static double Q2(double s, double b) {
        return  s * (s + b) / (2.0 * b * b);
    }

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
    static void compute_assumed_shear(
        double xi, double eta,
        fall_n::mesh::Cell<3>* geometry,
        const Eigen::Matrix3d& R,
        std::size_t dofs_per_node,
        Eigen::Matrix<double, 2, TotalDofs>& B_shear)
    {
        B_shear.setZero();

        static const double b = std::sqrt(3.0 / 5.0); // ≈ 0.7746

        // η nodes for cubic interpolation
        static constexpr std::array<double, 4> eta_nodes = {-1.0, -1.0/3.0, 1.0/3.0, 1.0};
        // ξ nodes for cubic interpolation
        static constexpr std::array<double, 4> xi_nodes  = {-1.0, -1.0/3.0, 1.0/3.0, 1.0};

        struct TyPt { double xi, eta; };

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
        Eigen::Matrix<double, 2, TotalDofs> B_cov =
            Eigen::Matrix<double, 2, TotalDofs>::Zero();

        // ── e_ξ3 assembly ──
        for (std::size_t t = 0; t < 12; ++t) {
            const double xi_t = tp_xi3[t].xi;
            const double eta_t = tp_xi3[t].eta;
            const double w = w_xi3[t];
            if (std::abs(w) < 1e-15) continue;

            const std::array<double, 2> pt = {xi_t, eta_t};
            Eigen::Matrix2d j_t = in_plane_jacobian(geometry, R, xi_t, eta_t);

            for (std::size_t I = 0; I < n_nodes; ++I) {
                const auto c = I * dofs_per_node;
                const double N_I = geometry->shape(I, pt);
                const double dN_dxi_I = geometry->shape_derivative(I, 0, pt);

                B_cov(0, c + 2) += w * dN_dxi_I;
                B_cov(0, c + 3) += w * (-j_t(1,0)) * N_I;
                B_cov(0, c + 4) += w * ( j_t(0,0)) * N_I;
            }
        }

        // ── e_η3 assembly ──
        for (std::size_t t = 0; t < 12; ++t) {
            const double xi_t = tp_eta3[t].xi;
            const double eta_t = tp_eta3[t].eta;
            const double w = w_eta3[t];
            if (std::abs(w) < 1e-15) continue;

            const std::array<double, 2> pt = {xi_t, eta_t};
            Eigen::Matrix2d j_t = in_plane_jacobian(geometry, R, xi_t, eta_t);

            for (std::size_t I = 0; I < n_nodes; ++I) {
                const auto c = I * dofs_per_node;
                const double N_I = geometry->shape(I, pt);
                const double dN_deta_I = geometry->shape_derivative(I, 1, pt);

                B_cov(1, c + 2) += w * dN_deta_I;
                B_cov(1, c + 3) += w * (-j_t(1,1)) * N_I;
                B_cov(1, c + 4) += w * ( j_t(0,1)) * N_I;
            }
        }

        // Transform covariant → local Cartesian
        Eigen::Matrix2d j_eval = in_plane_jacobian(geometry, R, xi, eta);
        Eigen::Matrix2d j_inv_T = j_eval.inverse().transpose();

        B_shear = j_inv_T * B_cov;
    }
};


}  // namespace fall_n::kin::shell

#endif // FALL_N_MITC_SHELL_POLICY_HH
