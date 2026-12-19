#pragma once

/// \file
/// Corotational kinematics of the 2-node beam element, kin::beam::Corotational, with exponential
/// and logarithmic maps and a consistent tangent, with its State<3> and Kinematics<2|3>
/// specializations, its BeamKinematicFormulationTraits record and its registration for the
/// beam_1d family. Implements [Crisfield1991_NLFEA_Vol1, Sec. 7.3] in 2D and Battini and Pacoste
/// (2002) in 3D.

#include <array>
#include <cstddef>
#include <cmath>
#include <numbers>

#include <Eigen/Dense>

#include <fall_n/kin/beam/Formulation.hh>
#include <fall_n/kin/beam/Axes.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/kin/beam/detail/rotation.hh>
#include <fall_n/kin/detail/scope.hh>

namespace fall_n::kin::beam {

/// Corotational beam kinematics with exponential and logarithmic maps and a consistent tangent.
///
/// The motion is split into the rigid motion of a corotated frame that follows the chord and a
/// deformation measured in that frame. The local beam is the linear 2-node element on L₀,
/// evaluated at the local deformational quantities (ū, θ̄₁, θ̄₂); its other local DOFs are zero.
/// - 2D: ū = l − L₀ and θ̄_I = θ_I − α, with l the current chord length and α the rigid rotation
///   of the chord [Crisfield1991_NLFEA_Vol1, Sec. 7.3].
/// - 3D: ū = l − L₀ and θ̄_I = log(R_rᵀ R_I R₀), with R_I the rotation of node I, R₀ the
///   reference frame (columns e₁⁰, e₂⁰, e₃⁰) and R_r = [r₁ r₂ r₃] the corotated frame: r₁ along
///   the current chord, r₃ = (r₁ × q)/|r₁ × q| with q = (R₁ + R₂) e₂⁰ / 2, and r₂ = r₃ × r₁
///   (Battini and Pacoste, Comput. Methods Appl. Mech. Engrg. 191 (2002) 1755–1789).
/// With f_l = (N, m̄₁, m̄₂) the reduced local force and B the variation of (ū, θ̄₁, θ̄₂) with the
/// global DOFs, the global internal force is Bᵀ f_l and the tangent is the material part Bᵀ K_l B
/// plus the geometric stiffness K_σ, the variation of Bᵀ at fixed f_l. Rigid rotations of any size
/// are filtered exactly; the strains in the corotated frame must stay small, since the local
/// element is linear.
///
/// Rotational DOFs in 3D: the solver keeps additive nodal rotation DOFs θ_I. Within a step
/// R_I = exp(θ_I − θ_c,I) R_c,I, where R_c,I and θ_c,I are the rotation and the DOF values at the
/// last commit, kept in State<3> (incremental rotation vector of Cardona and Géradin, 1988). The DOF
/// values are sums of incremental rotation vectors, not a total rotation vector. The rotational
/// entries of the internal force are spatial nodal moments, conjugate to spatial spins, and the
/// tangent is the derivative of that force with respect to the additive DOFs; it is not symmetric
/// in general.
struct Corotational {

    /// The local DOFs are nonlinear in the global DOFs; the global tangent needs the local force.
    static constexpr bool is_linear    = false;
    /// global_tangent adds the geometric stiffness K_σ, the variation of Bᵀ at fixed local force.
    static constexpr bool has_geometric_stiffness  = true;

    /// History between steps: empty in 2D; the committed nodal rotations in 3D (State<3> below).
    /// \tparam Dim space dimension, 2 or 3.
    template <std::size_t Dim>
    struct State : NoState<Dim> {};

    /// Kinematics for given global DOFs, specialized below for Dim = 2 and Dim = 3.
    /// \tparam Dim space dimension, 2 or 3.
    template <std::size_t Dim>
    struct Kinematics;

    /// Reference frame, the same as SmallRotation::make_axes; in 3D its axis e₂⁰ also defines q.
    /// \tparam Dim space dimension, 2 or 3.
    /// \param x0 reference position of the first node [L].
    /// \param x1 reference position of the second node [L].
    /// \return the reference frame, with length L₀ [L].
    /// \pre x1 ≠ x0 (not checked).
    template <std::size_t Dim>
    static Axes<Dim> make_axes(
        const Eigen::Vector<double, Dim>& x0,
        const Eigen::Vector<double, Dim>& x1)
    {
        return SmallRotation::make_axes<Dim>(x0, x1);
    }

    // ── 2D ──────────────────────────────────────────────────────────────

    /// 2D kinematics: current chord, rigid rotation α, local DOFs and B.
    ///
    /// With c, s the direction cosines of the current chord, β its angle and l its length,
    /// r = ∂l/∂u = (−c, −s, 0, c, s, 0) and z = l ∂β/∂u = (s, −c, 0, −s, c, 0). The local DOFs are
    /// θ̄₁ = θ₁ − α at entry 2, ū = l − L₀ at entry 3 and θ̄₂ = θ₂ − α at entry 5 (counted from 0),
    /// and B = [rᵀ; (e_θ₁ − z/l)ᵀ; (e_θ₂ − z/l)ᵀ], with e_θI the unit vector of the rotational DOF
    /// of node I [Crisfield1991_NLFEA_Vol1, Sec. 7.3]. α = β − β₀ is taken on the branch closest to
    /// the mean nodal rotation (θ₁ + θ₂)/2, so it stays continuous past ±π.
    /// \tparam Dim space dimension, 2.
    /// \tparam Vector Eigen vector of 6 entries.
    /// \param frame0 reference frame from make_axes; it gives β₀ and L₀.
    /// \param state unused (no history in 2D).
    /// \param x0, x1 reference positions of the two nodes [L].
    /// \param u global element DOFs (u_x, u_y, θ_z) per node, total from the reference [L, rad].
    /// \return the kinematics: current frame (rows (c, s) and (−s, c), length l), local DOFs, B,
    ///         r, z and l.
    /// \pre l > 0, and the deformational rotations θ̄_I are far below π, which the choice of the
    ///      branch of α relies on (not checked).
    template <std::size_t Dim, typename Vector>
        requires (Dim == 2)
    static Kinematics<Dim> evaluate(
        const Axes<Dim>& frame0, const State<Dim>& /*state*/,
        const Eigen::Vector<double, Dim>& x0, const Eigen::Vector<double, Dim>& x1,
        const Vector& u)
    {
        Kinematics<Dim> k;
        const Eigen::Vector2d dx = (x1 + Eigen::Vector2d{u[3], u[4]})
                                 - (x0 + Eigen::Vector2d{u[0], u[1]});
        k.l = dx.norm();
        const double c = dx[0] / k.l;
        const double s = dx[1] / k.l;

        // Rigid rotation of the chord, continuous past ±π: of the branches of
        // atan2 + 2πk, the one closest to the mean nodal rotation (the
        // deformational rotations of an element are far smaller than π).
        const double beta0 = std::atan2(frame0.R(0, 1), frame0.R(0, 0));
        const double mean = 0.5 * (u[2] + u[5]);
        const double alpha = mean + std::remainder(std::atan2(s, c) - beta0 - mean,
                                                   2.0 * std::numbers::pi);

        k.frame.length = k.l;
        k.frame.R << c, s, -s, c;
        k.r << -c, -s, 0.0, c, s, 0.0;
        k.z << s, -c, 0.0, -s, c, 0.0;
        k.B.row(0) = k.r.transpose();
        k.B.row(1) = -k.z.transpose() / k.l;
        k.B(1, 2) += 1.0;
        k.B.row(2) = -k.z.transpose() / k.l;
        k.B(2, 5) += 1.0;

        k.local.setZero();
        k.local[2] = u[2] - alpha;
        k.local[3] = k.l - frame0.length;
        k.local[5] = u[5] - alpha;
        return k;
    }

    // ── 3D ──────────────────────────────────────────────────────────────

    /// 3D kinematics: nodal rotations, corotated frame, local rotations and B.
    ///
    /// R_I = exp(Δθ_I) R_c,I with Δθ_I = θ_I − θ_c,I and R_c,I, θ_c,I from state. The corotated
    /// frame R_r follows the chord and q (see Corotational), and θ̄_I = log(R_rᵀ R_I R₀). With δp the
    /// variations of the nodal translations and the nodal spatial spins, E = blkdiag(R_r, R_r, R_r,
    /// R_r), and a bar for components in R_r, the spin of R_r is w̄_r = Gᵀ Eᵀ δp, with
    /// η = q̄₁/q̄₂ and η_IJ = q̄_IJ/q̄₂ in Gᵀ (q̄₃ = 0). The local spins are w̄_I − w̄_r = P_I Eᵀ δp,
    /// with P = [0 I 0 0; 0 0 0 I] − [Gᵀ; Gᵀ], and B = [rᵀ; T_s⁻¹(θ̄₁) P₁ Eᵀ; T_s⁻¹(θ̄₂) P₂ Eᵀ]
    /// maps δp to (δū, δθ̄₁, δθ̄₂) (Battini and Pacoste, 2002).
    /// \tparam Dim space dimension, 3.
    /// \tparam Vector Eigen vector of 12 entries.
    /// \param frame0 reference frame from make_axes (rows e₁⁰, e₂⁰, e₃⁰; length L₀).
    /// \param state committed nodal rotations R_c,I and DOF values θ_c,I.
    /// \param x0, x1 reference positions of the two nodes [L].
    /// \param u global element DOFs (u_x, u_y, u_z, θ_x, θ_y, θ_z) per node [L, rad].
    /// \return the kinematics: current frame (rows r₁, r₂, r₃; length l), local DOFs (θ̄₁ at
    ///         entries 3–5, ū at 6, θ̄₂ at 9–11, counted from 0) and the data of global_tangent.
    /// \pre l > 0; q̄₂ = |r₁ × q| > 0, that is q is not parallel to the chord; |θ̄_I| < π; all
    ///      not checked.
    template <std::size_t Dim, typename Vector>
        requires (Dim == 3)
    static Kinematics<Dim> evaluate(
        const Axes<Dim>& frame0, const State<Dim>& state,
        const Eigen::Vector<double, Dim>& x0, const Eigen::Vector<double, Dim>& x1,
        const Vector& u)
    {
        Kinematics<Dim> k;

        // Nodal rotations: R_I = exp(θ_I − θ_c,I) R_c,I.
        std::array<Eigen::Matrix3d, 2> R;
        for (int I = 0; I < 2; ++I) {
            k.dtheta[I] = Eigen::Vector3d{u[6 * I + 3], u[6 * I + 4], u[6 * I + 5]}
                        - state.theta[I];
            R[I] = detail::exp(k.dtheta[I]) * state.R[I];
        }

        // Corotated frame.
        const Eigen::Vector3d dx = (x1 + Eigen::Vector3d{u[6], u[7], u[8]})
                                 - (x0 + Eigen::Vector3d{u[0], u[1], u[2]});
        k.l = dx.norm();
        const double l = k.l;
        const Eigen::Vector3d r1 = dx / l;
        const Eigen::Matrix3d R0 = frame0.R.transpose();   // columns e₁⁰, e₂⁰, e₃⁰
        const Eigen::Vector3d q1 = R[0] * R0.col(1);
        const Eigen::Vector3d q2 = R[1] * R0.col(1);
        const Eigen::Vector3d q = 0.5 * (q1 + q2);
        const Eigen::Vector3d r3 = r1.cross(q).normalized();
        const Eigen::Vector3d r2 = r3.cross(r1);
        k.Rr.col(0) = r1;
        k.Rr.col(1) = r2;
        k.Rr.col(2) = r3;
        k.frame.length = l;
        k.frame.R = k.Rr.transpose();

        // Local rotations θ̄_I = log(R_rᵀ R_I R₀).
        for (int I = 0; I < 2; ++I)
            k.theta[I] = detail::log(k.Rr.transpose() * R[I] * R0);

        // Spin of the corotated frame, w̄_r = Gᵀ Eᵀ δp (local components), from
        // r₁ = Δx/l and r₃ ∝ r₁ × q; η = q̄₁/q̄₂ and η_Ij = q̄_Ij/q̄₂ (q̄₃ = 0).
        k.qb = k.Rr.transpose() * q;
        k.qI[0] = k.Rr.transpose() * q1;
        k.qI[1] = k.Rr.transpose() * q2;
        k.eta = k.qb[0] / k.qb[1];
        k.Gt.setZero();
        k.Gt(0, 2) =  k.eta / l;
        k.Gt(0, 3) =  0.5 * k.qI[0][1] / k.qb[1];
        k.Gt(0, 4) = -0.5 * k.qI[0][0] / k.qb[1];
        k.Gt(0, 8) = -k.eta / l;
        k.Gt(0, 9) =  0.5 * k.qI[1][1] / k.qb[1];
        k.Gt(0, 10) = -0.5 * k.qI[1][0] / k.qb[1];
        k.Gt(1, 2) =  1.0 / l;
        k.Gt(1, 8) = -1.0 / l;
        k.Gt(2, 1) = -1.0 / l;
        k.Gt(2, 7) =  1.0 / l;

        // Local spins of R̄_I: δθ̄ˢ_I = w̄_I − w̄_r = P_I δp̄.
        k.P.setZero();
        k.P.template block<3, 3>(0, 3).setIdentity();
        k.P.template block<3, 3>(3, 9).setIdentity();
        k.P.template block<3, 12>(0, 0) -= k.Gt;
        k.P.template block<3, 12>(3, 0) -= k.Gt;

        k.E.setZero();
        for (int b = 0; b < 4; ++b)
            k.E.template block<3, 3>(3 * b, 3 * b) = k.Rr;

        k.r.setZero();
        k.r.template segment<3>(0) = -r1;
        k.r.template segment<3>(6) =  r1;

        // B = [rᵀ; T_s⁻¹(θ̄₁) P₁ Eᵀ; T_s⁻¹(θ̄₂) P₂ Eᵀ], for spin variations.
        k.B.row(0) = k.r.transpose();
        for (int I = 0; I < 2; ++I) {
            k.Tinv[I] = detail::tangent_inverse(k.theta[I]);
            k.B.template block<3, 12>(1 + 3 * I, 0) =
                k.Tinv[I] * k.P.template block<3, 12>(3 * I, 0) * k.E.transpose();
        }

        k.local.setZero();
        k.local.template segment<3>(3) = k.theta[0];
        k.local[6] = l - frame0.length;
        k.local.template segment<3>(9) = k.theta[1];
        return k;
    }

    // ── Maps back to global ─────────────────────────────────────────────

    /// Global internal force f = Bᵀ f_l, with f_l = (N, M₁, M₂) in 2D and (N, m̄₁, m̄₂) in 3D.
    ///
    /// 2D: f = r N + (e_θ₁ − z/l) M₁ + (e_θ₂ − z/l) M₂ [Crisfield1991_NLFEA_Vol1, Sec. 7.3].
    /// 3D: f = r N + E Pᵀ n with n_I = T_s⁻ᵀ(θ̄_I) m̄_I; the rotational entries are spatial nodal
    /// moments in global components.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n entries.
    /// \param k kinematics from evaluate.
    /// \param f_local internal force of the local element in local DOF order [F, F·L]; only the
    ///        entries at ū, θ̄₁ and θ̄₂ are used.
    /// \return the global internal force [F, F·L].
    template <std::size_t Dim, typename Vector>
    static auto global_force(const Kinematics<Dim>& k, const Vector& f_local)
    {
        return (k.B.transpose() * reduce<Dim>(f_local)).eval();
    }

    /// Consistent global tangent: the material part Bᵀ K_l B plus the geometric stiffness K_σ.
    ///
    /// K_l = Sᵀ K_local S is the local tangent on (ū, θ̄₁, θ̄₂), and K_σ is the variation of
    /// f = Bᵀ f_l at fixed f_l.
    /// 2D: K_σ = (N/l) z zᵀ + ((M₁ + M₂)/l²)(r zᵀ + z rᵀ) [Crisfield1991_NLFEA_Vol1, Sec. 7.3].
    /// 3D: with f = r N + E Pᵀ n, K_σ collects the variations of r (N D₃ on the translations,
    /// D₃ = (I − r₁r₁ᵀ)/l), of E (−E Q Gᵀ Eᵀ), of P through the 1/l and the η terms of G, and of
    /// T_s⁻ᵀ(θ̄_I) (E Pᵀ blkdiag(∂n_I/∂θ̄_I T_s⁻¹(θ̄_I)) P Eᵀ). This tangent refers to the nodal
    /// spins; D_t = blkdiag(I, T_s(Δθ₁), I, T_s(Δθ₂)) maps it to the additive rotation DOFs:
    /// K_T = (Bᵀ K_l B + K_σ) D_t. K_T is not symmetric in general.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Matrix Eigen matrix of n×n entries.
    /// \tparam Vector Eigen vector of n entries.
    /// \param k kinematics from evaluate.
    /// \param K_local tangent stiffness of the local element in local DOF order.
    /// \param f_local internal force of the local element at the same state [F, F·L].
    /// \return the global tangent stiffness K_T, n×n.
    template <std::size_t Dim, typename Matrix, typename Vector>
    static auto global_tangent(const Kinematics<Dim>& k, const Matrix& K_local,
                               const Vector& f_local)
    {
        constexpr int n = Kinematics<Dim>::n;
        constexpr int m = Kinematics<Dim>::m;
        const auto& S = selector<Dim>();
        const Eigen::Matrix<double, m, m> K_l = S.transpose() * K_local * S;
        const Eigen::Vector<double, m> f_l = reduce<Dim>(f_local);
        Eigen::Matrix<double, n, n> K = k.B.transpose() * K_l * k.B;

        if constexpr (Dim == 2) {
            const double N = f_l[0];
            const double M = f_l[1] + f_l[2];
            K += (N / k.l) * k.z * k.z.transpose()
               + (M / (k.l * k.l)) * (k.r * k.z.transpose() + k.z * k.r.transpose());
            return K;
        } else {
            using detail::skew;
            const double N = f_l[0];
            const double l = k.l;
            const Eigen::Vector3d mb1 = f_l.template segment<3>(1);
            const Eigen::Vector3d mb2 = f_l.template segment<3>(4);
            Eigen::Vector<double, 6> nv;                       // n_I = T_s⁻ᵀ(θ̄_I) m̄_I
            nv.template segment<3>(0) = k.Tinv[0].transpose() * mb1;
            nv.template segment<3>(3) = k.Tinv[1].transpose() * mb2;
            const Eigen::Vector3d v = nv.template segment<3>(0) + nv.template segment<3>(3);
            const Eigen::Vector<double, 12> y = k.P.transpose() * nv;   // Pᵀ n

            // N δr: D₃ = (I − r₁r₁ᵀ)/l on the translations.
            const Eigen::Vector3d r1 = k.Rr.col(0);
            const Eigen::Matrix3d D3 =
                (Eigen::Matrix3d::Identity() - r1 * r1.transpose()) / l;
            Eigen::Matrix<double, 12, 12> Km = Eigen::Matrix<double, 12, 12>::Zero();
            Km.template block<3, 3>(0, 0) =  N * D3;
            Km.template block<3, 3>(0, 6) = -N * D3;
            Km.template block<3, 3>(6, 0) = -N * D3;
            Km.template block<3, 3>(6, 6) =  N * D3;

            // Variation of E at fixed Pᵀn: −E Q Gᵀ Eᵀ, Q = [skew(y_b)] by blocks.
            Eigen::Matrix<double, 12, 3> Q;
            for (int b = 0; b < 4; ++b)
                Q.template block<3, 3>(3 * b, 0) = detail::skew(y.template segment<3>(3 * b));
            Km -= k.E * Q * k.Gt * k.E.transpose();

            // Variation of P through the 1/l of G at fixed n: (1/l) E g rᵀ.
            Eigen::Vector<double, 12> g = Eigen::Vector<double, 12>::Zero();
            g[1] = -v[2] / l;
            g[2] = (k.eta * v[0] + v[1]) / l;
            g[7] =  v[2] / l;
            g[8] = -(k.eta * v[0] + v[1]) / l;
            Km += (k.E * g) * k.r.transpose() / l;

            // Variation of P through η and η_Ij at fixed n: −v₀ E H J Eᵀ, with
            // δq̄_I = −skew(q̄_I) P_I δp̄.
            const double q2 = k.qb[1];
            const Eigen::Matrix<double, 3, 12> M1 =
                -detail::skew(k.qI[0]) * k.P.template block<3, 12>(0, 0);
            const Eigen::Matrix<double, 3, 12> M2 =
                -detail::skew(k.qI[1]) * k.P.template block<3, 12>(3, 0);
            const Eigen::Matrix<double, 3, 12> Mq = 0.5 * (M1 + M2);
            Eigen::Matrix<double, 5, 12> J;
            J.row(0) = (Mq.row(0) - k.eta * Mq.row(1)) / q2;                // η
            J.row(1) = (M1.row(0) - (k.qI[0][0] / q2) * Mq.row(1)) / q2;   // η₁₁
            J.row(2) = (M1.row(1) - (k.qI[0][1] / q2) * Mq.row(1)) / q2;   // η₁₂
            J.row(3) = (M2.row(0) - (k.qI[1][0] / q2) * Mq.row(1)) / q2;   // η₂₁
            J.row(4) = (M2.row(1) - (k.qI[1][1] / q2) * Mq.row(1)) / q2;   // η₂₂
            Eigen::Matrix<double, 12, 5> H = Eigen::Matrix<double, 12, 5>::Zero();
            H(2, 0) =  1.0 / l;
            H(8, 0) = -1.0 / l;
            H(4, 1) = -0.5;
            H(3, 2) =  0.5;
            H(10, 3) = -0.5;
            H(9, 4) =  0.5;
            Km -= v[0] * (k.E * H * J * k.E.transpose());

            // Variation of T_s⁻ᵀ(θ̄_I) at fixed m̄_I.
            Eigen::Matrix<double, 6, 6> Kh = Eigen::Matrix<double, 6, 6>::Zero();
            Kh.template block<3, 3>(0, 0) =
                detail::tangent_inverse_jacobian(k.theta[0], mb1) * k.Tinv[0];
            Kh.template block<3, 3>(3, 3) =
                detail::tangent_inverse_jacobian(k.theta[1], mb2) * k.Tinv[1];
            Km += k.E * k.P.transpose() * Kh * k.P * k.E.transpose();

            K += Km;

            // Spin variations to additive DOF variations: δw_I = T_s(Δθ_I) δθ_I.
            Eigen::Matrix<double, 12, 12> Dt = Eigen::Matrix<double, 12, 12>::Identity();
            Dt.template block<3, 3>(3, 3) = detail::tangent(k.dtheta[0]);
            Dt.template block<3, 3>(9, 9) = detail::tangent(k.dtheta[1]);
            return (K * Dt).eval();
        }
    }

    /// Stores the nodal rotations of a converged configuration in 3D; does nothing in 2D.
    ///
    /// R_c,I ← exp(θ_I − θ_c,I) R_c,I and θ_c,I ← θ_I, so later steps measure their increments
    /// from this configuration. A second call with the same u leaves the state unchanged. A
    /// rejected step needs no undo, since only commit changes the state.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n entries.
    /// \param state history to update.
    /// \param u converged global element DOFs [L, rad].
    /// \pre u is the converged configuration of the current step (not checked).
    template <std::size_t Dim, typename Vector>
    static void commit(State<Dim>& state, const Vector& u)
    {
        if constexpr (Dim == 3) {
            for (int I = 0; I < 2; ++I) {
                const Eigen::Vector3d theta{u[6 * I + 3], u[6 * I + 4], u[6 * I + 5]};
                state.R[I] = detail::exp(theta - state.theta[I]) * state.R[I];
                state.theta[I] = theta;
            }
        }
    }

private:
    /// Selection matrix S (n × m) that places the reduced local DOFs (ū, θ̄₁, θ̄₂) in the local DOFs.
    template <std::size_t Dim>
    static const auto& selector()
    {
        using Kin = Kinematics<Dim>;
        static const auto S = [] {
            Eigen::Matrix<double, Kin::n, Kin::m> s =
                Eigen::Matrix<double, Kin::n, Kin::m>::Zero();
            if constexpr (Dim == 2) {
                s(3, 0) = 1.0;   // ū: axial DOF of node 2
                s(2, 1) = 1.0;   // θ̄₁
                s(5, 2) = 1.0;   // θ̄₂
            } else {
                s(6, 0) = 1.0;
                for (int j = 0; j < 3; ++j) {
                    s(3 + j, 1 + j) = 1.0;
                    s(9 + j, 4 + j) = 1.0;
                }
            }
            return s;
        }();
        return S;
    }

    /// Reduced local force f_l = Sᵀ f_local: (N, M₁, M₂) in 2D or (N, m̄₁, m̄₂) in 3D [F, F·L].
    template <std::size_t Dim, typename Vector>
    static Eigen::Vector<double, Kinematics<Dim>::m> reduce(const Vector& f_local)
    {
        return selector<Dim>().transpose() * f_local;
    }
};

/// Committed nodal rotations of the 3D corotational beam.
template <>
struct Corotational::State<3> {
    /// R_c,I: rotation of node I from the reference at the last commit [-]; identity at the start.
    std::array<Eigen::Matrix3d, 2> R{Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
    /// θ_c,I: rotational DOF values of node I at the last commit [rad]; zero at the start.
    std::array<Eigen::Vector3d, 2> theta{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
};

/// Kinematics of the 2D corotational beam.
template <>
struct Corotational::Kinematics<2> {
    static constexpr int n = 6;   ///< element DOFs
    static constexpr int m = 3;   ///< reduced local DOFs (ū, θ̄₁, θ̄₂)
    Axes<2> frame;                      ///< current frame: rows (c, s) and (−s, c); length l
    Eigen::Vector<double, 6> local;     ///< local DOFs: θ̄₁ at 2, ū at 3, θ̄₂ at 5, else 0 [L, rad]
    Eigen::Matrix<double, 3, 6> B;      ///< B = ∂(ū, θ̄₁, θ̄₂)/∂u
    Eigen::Vector<double, 6> r, z;      ///< r = ∂l/∂u and z = l ∂β/∂u, β the chord angle [-]
    double l{0.0};                      ///< current chord length l [L]
};

/// Kinematics of the 3D corotational beam, with the data that global_tangent needs.
template <>
struct Corotational::Kinematics<3> {
    static constexpr int n = 12;  ///< element DOFs
    static constexpr int m = 7;   ///< reduced local DOFs (ū, θ̄₁, θ̄₂)
    Axes<3> frame;                          ///< current frame: rows r₁, r₂, r₃; length l
    Eigen::Vector<double, 12> local;        ///< local DOFs: θ̄₁ at 3–5, ū at 6, θ̄₂ at 9–11 [L, rad]
    Eigen::Matrix<double, 7, 12> B;         ///< B: maps δp (translations, spins) to (δū, δθ̄₁, δθ̄₂)
    Eigen::Matrix3d Rr;                     ///< corotated frame R_r, columns r₁ r₂ r₃ [-]
    Eigen::Matrix<double, 12, 12> E;        ///< E = blkdiag(R_r, R_r, R_r, R_r) [-]
    Eigen::Matrix<double, 3, 12> Gt;        ///< Gᵀ: spin of R_r in R_r components, w̄_r = Gᵀ Eᵀ δp
    Eigen::Matrix<double, 6, 12> P;         ///< P = [P₁; P₂]: local spins of R̄₁ and R̄₂
    Eigen::Vector<double, 12> r;            ///< r = ∂l/∂u = (−r₁, 0, r₁, 0) [-]
    std::array<Eigen::Vector3d, 2> theta;   ///< local rotations θ̄_I [rad]
    std::array<Eigen::Vector3d, 2> dtheta;  ///< Δθ_I = θ_I − θ_c,I, increments since the commit [rad]
    std::array<Eigen::Matrix3d, 2> Tinv;    ///< T_s⁻¹(θ̄_I) [-]
    std::array<Eigen::Vector3d, 2> qI;      ///< q̄_I = R_rᵀ R_I e₂⁰, nodal e₂ axis in R_r [-]
    Eigen::Vector3d qb;                     ///< q̄ = R_rᵀ q, with q̄₃ = 0 [-]
    double eta{0.0};                        ///< η = q̄₁/q̄₂ [-]
    double l{0.0};                          ///< current chord length l [L]
};

static_assert(Formulation<Corotational, 2>);
static_assert(Formulation<Corotational, 3>);

/// The corotational beam is a corotational formulation.
template <>
struct BeamKinematicFormulationTraits<Corotational> {
    /// Formulation kind: corotational.
    static constexpr FormulationKind formulation_kind =
        FormulationKind::corotational;
    /// Declared support scope of this formulation for the beam_1d family.
    static constexpr FamilyFormulationAuditScope audit_scope =
        canonical_family_formulation_audit_scope(
            ElementFamilyKind::beam_1d,
            formulation_kind);
};

}  // namespace fall_n::kin::beam

namespace fall_n::kin {

/// Registers Corotational as a kinematic formulation of the beam_1d element family.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::beam_1d, beam::Corotational> {
    /// The formulation can be used with the beam_1d family.
    static constexpr bool available = true;
    /// Declared support scope, taken from BeamKinematicFormulationTraits.
    static constexpr FamilyFormulationAuditScope audit_scope =
        beam::BeamKinematicFormulationTraits<beam::Corotational>::audit_scope;
};

}  // namespace fall_n::kin
