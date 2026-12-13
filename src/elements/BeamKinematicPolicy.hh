#ifndef FALL_N_BEAM_KINEMATIC_POLICY_HH
#define FALL_N_BEAM_KINEMATIC_POLICY_HH

// =============================================================================
//  BeamKinematicPolicy.hh — kinematic formulations of the 2-node beam element
// =============================================================================
//
//  A policy maps the global element DOFs to the local DOFs of a linear 2-node
//  beam defined on the reference length L₀, and maps the local internal force
//  and tangent back to global ones. BeamElement evaluates the sections on the
//  local DOFs and calls the policy for everything else.
//
//    beam::SmallRotation — the local frame is the reference frame: local DOFs
//                          are T₀·u and the transformation is linear.
//
//    beam::Corotational  — consistent corotational formulation. The motion of
//                          the element is split into the rigid motion of a
//                          frame that follows the chord and a small
//                          deformation in that frame; the internal force and
//                          the tangent are the exact variations of the
//                          transformation, with no limit on the rotations.
//                            2D: Crisfield (1991), Vol. 1, Sec. 7.3.
//                            3D: Battini and Pacoste (2002), CMAME 191,
//                                1755-1789, with the nodal rotations updated
//                                incrementally (Cardona and Géradin 1988).
//
//  Interface of a policy P (Dim = 2 or 3, n = 6 or 12 element DOFs):
//    P::is_geometrically_linear, P::needs_geometric_stiffness   flags
//    P::State<Dim>      history kept between steps (the committed nodal
//                       rotations of the 3D corotational beam; empty else)
//    P::compute_frame   reference frame from the reference node positions
//    P::evaluate        kinematics for global DOFs u: current frame, local
//                       DOFs (n) and the data the two maps below need
//    P::global_force    global internal force from the local one
//    P::global_tangent  global tangent from the local tangent and force
//    P::commit          updates State<Dim> once a step has converged
//
//  Rotational DOFs of the 3D corotational beam. The solver keeps additive
//  nodal rotation DOFs; within a step the nodal rotation is
//  R = exp(θ − θ_c) R_c, where R_c and θ_c are the rotation and the DOF values
//  at the last commit. The rotational entries of the internal force are
//  spatial moments, so equilibrium holds for spatial nodal moments, and the
//  tangent is the derivative of that force with respect to the additive DOFs;
//  it is not symmetric away from equilibrium. The rotational DOF values are
//  sums of incremental rotation vectors, not a total rotation vector.
//
// =============================================================================

#include <array>
#include <cstddef>
#include <cmath>
#include <concepts>
#include <numbers>

#include <Eigen/Dense>

#include "../continuum/FormulationScopeAudit.hh"

namespace beam {

// =============================================================================
//  BeamKinematicPolicyConcept — minimal compile-time interface
// =============================================================================

template <typename P>
concept BeamKinematicPolicyConcept = requires {
    { P::is_geometrically_linear }   -> std::convertible_to<bool>;
    { P::needs_geometric_stiffness } -> std::convertible_to<bool>;
};


// =============================================================================
//  FrameData — an element frame
// =============================================================================

template <std::size_t Dim>
struct FrameData {
    Eigen::Matrix<double, Dim, Dim> R;   ///< rows: local axes in global components
    double length{0.0};                   ///< chord length
};

/// Empty history for policies that keep none.
template <std::size_t Dim>
struct NoState {};


// =============================================================================
//  Rotation algebra on SO(3)
// =============================================================================
//
//  exp maps a rotation vector θ (angle |θ| about θ/|θ|) to its rotation matrix.
//  tangent(θ) is T_s(θ), defined by d exp(θ) = (T_s(θ) dθ)^ exp(θ) (spatial
//  spin); tangent_inverse(θ) is its inverse. Small angles use Taylor series.

namespace rotation {

inline Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d S;
    S <<  0.0, -v[2],  v[1],
         v[2],   0.0, -v[0],
        -v[1],  v[0],   0.0;
    return S;
}

inline Eigen::Matrix3d exp(const Eigen::Vector3d& theta)
{
    const double phi = theta.norm();
    const Eigen::Matrix3d S = skew(theta);
    double a, b;   // R = I + a S + b S²
    if (phi < 1.0e-4) {
        const double p2 = phi * phi;
        a = 1.0 - p2 / 6.0;
        b = 0.5 - p2 / 24.0;
    } else {
        a = std::sin(phi) / phi;
        b = (1.0 - std::cos(phi)) / (phi * phi);
    }
    return Eigen::Matrix3d::Identity() + a * S + b * S * S;
}

/// Rotation vector of R, with angle in [0, π].
inline Eigen::Vector3d log(const Eigen::Matrix3d& R)
{
    const Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
}

inline Eigen::Matrix3d tangent(const Eigen::Vector3d& theta)
{
    const double phi = theta.norm();
    const Eigen::Matrix3d S = skew(theta);
    double a, b;   // T_s = I + a S + b S²
    if (phi < 1.0e-4) {
        const double p2 = phi * phi;
        a = 0.5 - p2 / 24.0;
        b = 1.0 / 6.0 - p2 / 120.0;
    } else {
        a = (1.0 - std::cos(phi)) / (phi * phi);
        b = (phi - std::sin(phi)) / (phi * phi * phi);
    }
    return Eigen::Matrix3d::Identity() + a * S + b * S * S;
}

/// α(φ) = (1 − (φ/2) cot(φ/2)) / φ² of T_s⁻¹ = I − S/2 + α S², and α'(φ)/φ.
inline std::array<double, 2> inverse_coefficients(double phi)
{
    if (phi < 1.0e-3) {
        const double p2 = phi * phi;
        return {1.0 / 12.0 + p2 / 720.0 + p2 * p2 / 30240.0,
                1.0 / 360.0 + p2 / 7560.0};
    }
    const double half = 0.5 * phi;
    const double c = half / std::tan(half);
    const double dc = 0.5 / std::tan(half) - 0.25 * phi / (std::sin(half) * std::sin(half));
    const double alpha = (1.0 - c) / (phi * phi);
    const double dalpha = -dc / (phi * phi) - 2.0 * (1.0 - c) / (phi * phi * phi);
    return {alpha, dalpha / phi};
}

inline Eigen::Matrix3d tangent_inverse(const Eigen::Vector3d& theta)
{
    const Eigen::Matrix3d S = skew(theta);
    const double alpha = inverse_coefficients(theta.norm())[0];
    return Eigen::Matrix3d::Identity() - 0.5 * S + alpha * S * S;
}

/// ∂(T_s⁻ᵀ(θ) m)/∂θ, with T_s⁻ᵀ(θ) m = m + θ×m/2 + α θ×(θ×m).
inline Eigen::Matrix3d tangent_inverse_transpose_derivative(const Eigen::Vector3d& theta,
                                                            const Eigen::Vector3d& m)
{
    const double phi = theta.norm();
    const auto [alpha, dalpha_phi] = inverse_coefficients(phi);
    const double tm = theta.dot(m);
    const Eigen::Vector3d ttm = theta * tm - phi * phi * m;   // θ×(θ×m)
    return -0.5 * skew(m)
           + dalpha_phi * ttm * theta.transpose()
           + alpha * (tm * Eigen::Matrix3d::Identity() + theta * m.transpose()
                      - 2.0 * m * theta.transpose());
}

}  // namespace rotation


// =============================================================================
//  SmallRotation — linear kinematics
// =============================================================================

struct SmallRotation {

    static constexpr bool is_geometrically_linear    = true;
    static constexpr bool needs_geometric_stiffness  = false;

    template <std::size_t Dim>
    using State = NoState<Dim>;

    //  2D: e₁ = (x₁ − x₀)/L, e₂ = e₁ turned by +90°.
    //  3D: e₁ along the chord, e₂ = (z × e₁)/|z × e₁| (x instead of z when the
    //      chord is nearly vertical), e₃ = e₁ × e₂.
    template <std::size_t Dim>
    static FrameData<Dim> compute_frame(
        const Eigen::Vector<double, Dim>& x0,
        const Eigen::Vector<double, Dim>& x1)
    {
        FrameData<Dim> fd;
        const Eigen::Vector<double, Dim> dx = x1 - x0;
        fd.length = dx.norm();
        const Eigen::Vector<double, Dim> e1 = dx / fd.length;

        if constexpr (Dim == 2) {
            fd.R.row(0) = e1.transpose();
            fd.R(1, 0) = -e1[1];
            fd.R(1, 1) =  e1[0];
        } else {
            Eigen::Vector3d ref = Eigen::Vector3d::UnitZ();
            if (std::abs(e1.dot(ref)) > 0.99)
                ref = Eigen::Vector3d::UnitX();
            const Eigen::Vector3d e2 = ref.cross(e1).normalized();
            const Eigen::Vector3d e3 = e1.cross(e2);
            fd.R.row(0) = e1.transpose();
            fd.R.row(1) = e2.transpose();
            fd.R.row(2) = e3.transpose();
        }
        return fd;
    }

    /// Block-diagonal rotation of the element DOFs to the frame `R`.
    template <std::size_t Dim>
    static auto transformation(const Eigen::Matrix<double, Dim, Dim>& R)
    {
        constexpr int n = (Dim == 2) ? 6 : 12;
        Eigen::Matrix<double, n, n> T = Eigen::Matrix<double, n, n>::Zero();
        if constexpr (Dim == 2) {
            for (int node = 0; node < 2; ++node) {
                T.template block<2, 2>(3 * node, 3 * node) = R;
                T(3 * node + 2, 3 * node + 2) = 1.0;
            }
        } else {
            for (int block = 0; block < 4; ++block)
                T.template block<3, 3>(3 * block, 3 * block) = R;
        }
        return T;
    }

    template <std::size_t Dim>
    struct Kinematics {
        static constexpr int n = (Dim == 2) ? 6 : 12;
        FrameData<Dim> frame;
        Eigen::Vector<double, n> local;
        Eigen::Matrix<double, n, n> T;
    };

    template <std::size_t Dim, typename Vector>
    static Kinematics<Dim> evaluate(
        const FrameData<Dim>& frame0, const State<Dim>& /*state*/,
        const Eigen::Vector<double, Dim>& /*x0*/, const Eigen::Vector<double, Dim>& /*x1*/,
        const Vector& u)
    {
        Kinematics<Dim> k;
        k.frame = frame0;
        k.T = transformation<Dim>(frame0.R);
        k.local = k.T * u;
        return k;
    }

    template <std::size_t Dim, typename Vector>
    static auto global_force(const Kinematics<Dim>& k, const Vector& f_local)
    {
        return (k.T.transpose() * f_local).eval();
    }

    template <std::size_t Dim, typename Matrix, typename Vector>
    static auto global_tangent(const Kinematics<Dim>& k, const Matrix& K_local,
                               const Vector& /*f_local*/)
    {
        return (k.T.transpose() * K_local * k.T).eval();
    }

    template <std::size_t Dim, typename Vector>
    static void commit(State<Dim>& /*state*/, const Vector& /*u*/) {}
};

static_assert(BeamKinematicPolicyConcept<SmallRotation>);


// =============================================================================
//  Corotational — consistent corotational kinematics
// =============================================================================
//
//  Local DOFs of the linear element on L₀ (the other entries are zero):
//    2D: ū = l − L₀ at the axial DOF of node 2, θ̄_I = θ_I − α at the
//        rotations, with α the rigid rotation of the chord.
//    3D: ū = l − L₀, θ̄_I = log(R_rᵀ R_I R₀) at the rotations of node I, with
//        R_r = [r₁ r₂ r₃] the corotated frame: r₁ along the current chord,
//        r₃ ∝ r₁ × q with q = (R₁ + R₂) R₀ e₂ / 2, and r₂ = r₃ × r₁.
//  The reduced local force is f_l = (N, m̄₁, m̄₂) and the global internal force
//  is Bᵀ f_l, with B the variation of (ū, θ̄₁, θ̄₂) with the global DOFs.
//
// =============================================================================

struct Corotational {

    static constexpr bool is_geometrically_linear    = false;
    static constexpr bool needs_geometric_stiffness  = true;

    template <std::size_t Dim>
    struct State : NoState<Dim> {};

    template <std::size_t Dim>
    struct Kinematics;

    template <std::size_t Dim>
    static FrameData<Dim> compute_frame(
        const Eigen::Vector<double, Dim>& x0,
        const Eigen::Vector<double, Dim>& x1)
    {
        return SmallRotation::compute_frame<Dim>(x0, x1);
    }

    // ── 2D ──────────────────────────────────────────────────────────────
    //
    //  r = ∂l/∂u = (−c, −s, 0, c, s, 0), z = l ∂β/∂u = (s, −c, 0, −s, c, 0).
    //  f = r N + (e_θ₁ − z/l) M₁ + (e_θ₂ − z/l) M₂
    //  K = Bᵀ K_l B + (N/l) z zᵀ + ((M₁ + M₂)/l²)(r zᵀ + z rᵀ)

    template <std::size_t Dim, typename Vector>
        requires (Dim == 2)
    static Kinematics<Dim> evaluate(
        const FrameData<Dim>& frame0, const State<Dim>& /*state*/,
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

    template <std::size_t Dim, typename Vector>
        requires (Dim == 3)
    static Kinematics<Dim> evaluate(
        const FrameData<Dim>& frame0, const State<Dim>& state,
        const Eigen::Vector<double, Dim>& x0, const Eigen::Vector<double, Dim>& x1,
        const Vector& u)
    {
        Kinematics<Dim> k;

        // Nodal rotations: R_I = exp(θ_I − θ_c,I) R_c,I.
        std::array<Eigen::Matrix3d, 2> R;
        for (int I = 0; I < 2; ++I) {
            k.dtheta[I] = Eigen::Vector3d{u[6 * I + 3], u[6 * I + 4], u[6 * I + 5]}
                        - state.theta[I];
            R[I] = rotation::exp(k.dtheta[I]) * state.R[I];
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
            k.theta[I] = rotation::log(k.Rr.transpose() * R[I] * R0);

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
            k.Tinv[I] = rotation::tangent_inverse(k.theta[I]);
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

    template <std::size_t Dim, typename Vector>
    static auto global_force(const Kinematics<Dim>& k, const Vector& f_local)
    {
        return (k.B.transpose() * reduce<Dim>(f_local)).eval();
    }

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
            using rotation::skew;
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
                Q.template block<3, 3>(3 * b, 0) = skew(y.template segment<3>(3 * b));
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
                -skew(k.qI[0]) * k.P.template block<3, 12>(0, 0);
            const Eigen::Matrix<double, 3, 12> M2 =
                -skew(k.qI[1]) * k.P.template block<3, 12>(3, 0);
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
                rotation::tangent_inverse_transpose_derivative(k.theta[0], mb1) * k.Tinv[0];
            Kh.template block<3, 3>(3, 3) =
                rotation::tangent_inverse_transpose_derivative(k.theta[1], mb2) * k.Tinv[1];
            Km += k.E * k.P.transpose() * Kh * k.P * k.E.transpose();

            K += Km;

            // Spin variations to additive DOF variations: δw_I = T_s(Δθ_I) δθ_I.
            Eigen::Matrix<double, 12, 12> Dt = Eigen::Matrix<double, 12, 12>::Identity();
            Dt.template block<3, 3>(3, 3) = rotation::tangent(k.dtheta[0]);
            Dt.template block<3, 3>(9, 9) = rotation::tangent(k.dtheta[1]);
            return (K * Dt).eval();
        }
    }

    template <std::size_t Dim, typename Vector>
    static void commit(State<Dim>& state, const Vector& u)
    {
        if constexpr (Dim == 3) {
            for (int I = 0; I < 2; ++I) {
                const Eigen::Vector3d theta{u[6 * I + 3], u[6 * I + 4], u[6 * I + 5]};
                state.R[I] = rotation::exp(theta - state.theta[I]) * state.R[I];
                state.theta[I] = theta;
            }
        }
    }

private:
    /// Position of the reduced local DOFs (ū, θ̄...) in the local DOF vector.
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

    /// Reduced local force f_l = Sᵀ f_local: (N, M₁, M₂) or (N, m̄₁, m̄₂).
    template <std::size_t Dim, typename Vector>
    static Eigen::Vector<double, Kinematics<Dim>::m> reduce(const Vector& f_local)
    {
        return selector<Dim>().transpose() * f_local;
    }
};

/// Committed nodal rotations of the 3D corotational beam.
template <>
struct Corotational::State<3> {
    std::array<Eigen::Matrix3d, 2> R{Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
    std::array<Eigen::Vector3d, 2> theta{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
};

template <>
struct Corotational::Kinematics<2> {
    static constexpr int n = 6;   ///< element DOFs
    static constexpr int m = 3;   ///< reduced local DOFs (ū, θ̄₁, θ̄₂)
    FrameData<2> frame;
    Eigen::Vector<double, 6> local;
    Eigen::Matrix<double, 3, 6> B;
    Eigen::Vector<double, 6> r, z;
    double l{0.0};
};

template <>
struct Corotational::Kinematics<3> {
    static constexpr int n = 12;  ///< element DOFs
    static constexpr int m = 7;   ///< reduced local DOFs (ū, θ̄₁, θ̄₂)
    FrameData<3> frame;
    Eigen::Vector<double, 12> local;
    Eigen::Matrix<double, 7, 12> B;
    Eigen::Matrix3d Rr;                     ///< corotated frame, columns r₁ r₂ r₃
    Eigen::Matrix<double, 12, 12> E;        ///< blkdiag(R_r) four times
    Eigen::Matrix<double, 3, 12> Gt;        ///< Gᵀ: spin of the corotated frame
    Eigen::Matrix<double, 6, 12> P;         ///< local spins of R̄₁ and R̄₂
    Eigen::Vector<double, 12> r;            ///< ∂l/∂u
    std::array<Eigen::Vector3d, 2> theta;   ///< local rotations θ̄_I
    std::array<Eigen::Vector3d, 2> dtheta;  ///< rotation increments since the commit
    std::array<Eigen::Matrix3d, 2> Tinv;    ///< T_s⁻¹(θ̄_I)
    std::array<Eigen::Vector3d, 2> qI;      ///< q_I in the corotated frame
    Eigen::Vector3d qb;                     ///< q in the corotated frame
    double eta{0.0};
    double l{0.0};
};

static_assert(BeamKinematicPolicyConcept<Corotational>);

template <typename Policy>
struct BeamKinematicFormulationTraits;

template <>
struct BeamKinematicFormulationTraits<SmallRotation> {
    static constexpr continuum::FormulationKind formulation_kind =
        continuum::FormulationKind::small_strain;
    static constexpr continuum::FamilyFormulationAuditScope audit_scope =
        continuum::canonical_family_formulation_audit_scope(
            continuum::ElementFamilyKind::beam_1d,
            formulation_kind);
};

template <>
struct BeamKinematicFormulationTraits<Corotational> {
    static constexpr continuum::FormulationKind formulation_kind =
        continuum::FormulationKind::corotational;
    static constexpr continuum::FamilyFormulationAuditScope audit_scope =
        continuum::canonical_family_formulation_audit_scope(
            continuum::ElementFamilyKind::beam_1d,
            formulation_kind);
};

} // namespace beam

namespace continuum {

template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::beam_1d, beam::SmallRotation> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        beam::BeamKinematicFormulationTraits<beam::SmallRotation>::audit_scope;
};

template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::beam_1d, beam::Corotational> {
    static constexpr bool available = true;
    static constexpr FamilyFormulationAuditScope audit_scope =
        beam::BeamKinematicFormulationTraits<beam::Corotational>::audit_scope;
};

} // namespace continuum

#endif // FALL_N_BEAM_KINEMATIC_POLICY_HH
