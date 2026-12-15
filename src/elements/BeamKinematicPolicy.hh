#ifndef FALL_N_BEAM_KINEMATIC_POLICY_HH
#define FALL_N_BEAM_KINEMATIC_POLICY_HH

/// \file
/// Kinematic formulations of the 2-node beam element, passed to BeamElement as a template argument.
/// A formulation maps the global element DOFs to the DOFs of a linear local beam on the reference
/// length L₀ and maps the local internal force and tangent back to global ones. Provides the
/// concept Formulation, the frame Axes, SmallRotation, Corotational and the SO(3) maps exp, log and
/// T_s. Implements [Crisfield1991_NLFEA_Vol1, Sec. 7.3] in 2D and Battini and Pacoste (2002) in 3D.

#include <array>
#include <cstddef>
#include <cmath>
#include <concepts>
#include <numbers>

#include <Eigen/Dense>

#include "../continuum/FormulationScopeAudit.hh"

namespace fall_n::kin::beam {

/// Compile-time flags that BeamElement requires from a beam formulation P.
///
/// The concept checks only the two flags. BeamElement also uses the following members, which the
/// compiler checks when the element is instantiated (Dim = 2 or 3, n = 6 or 12 element DOFs):
/// - `P::State<Dim>`: history kept between converged steps;
/// - `P::Kinematics<Dim>`: result of `evaluate`, with members `frame` (Axes) and `local` (n DOFs);
/// - `P::make_axes<Dim>(x0, x1)`: reference frame from the reference node positions;
/// - `P::evaluate<Dim>(frame0, state, x0, x1, u)`: kinematics for the global element DOFs u;
/// - `P::global_force<Dim>(k, f_local)`: global internal force from the local one;
/// - `P::global_tangent<Dim>(k, K_local, f_local)`: global tangent from the local tangent and force;
/// - `P::commit<Dim>(state, u)`: update of `State<Dim>` at a converged configuration.
/// The global DOFs of a node are (u_x, u_y, θ_z) in 2D and (u_x, u_y, u_z, θ_x, θ_y, θ_z) in 3D;
/// the local DOFs have the same order, in the local axes.
/// \tparam P formulation type; `P::is_linear` and `P::has_geometric_stiffness` convert to bool.
template <typename P>
concept Formulation = requires {
    { P::is_linear }   -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
};


/// Element frame of a beam: the triad of local axes and the chord length.
///
/// Row i of R is the local axis e_i in global components, so R is orthogonal and maps global to
/// local components, v_local = R v_global. A reference frame has length L₀; the current frame of
/// the corotational beam has the current chord length l.
/// \tparam Dim space dimension, 2 or 3.
template <std::size_t Dim>
struct Axes {
    Eigen::Matrix<double, Dim, Dim> R;   ///< rows: local axes e_i in global components [-]
    double length{0.0};                   ///< chord length between the two nodes [L]
};

/// Empty history for formulations that keep none between converged steps.
/// \tparam Dim space dimension, 2 or 3.
template <std::size_t Dim>
struct NoState {};


/// SO(3) helpers of the 3D corotational beam.
///
/// θ is a rotation vector with angle φ = |θ| [rad] about the axis θ/φ, and S = skew(θ). exp maps θ
/// to its rotation matrix and log is its inverse for φ ≤ π. tangent(θ) is T_s(θ), defined by
/// d exp(θ) = skew(T_s(θ) dθ) exp(θ): it maps a variation of θ to the spatial spin of exp(θ).
/// The closed forms of exp, tangent and inverse_coefficients divide by powers of φ, so below a
/// threshold each of them uses a Taylor series.
namespace detail {

/// Skew-symmetric matrix of v (hat map): skew(v) w = v × w for every w.
/// \param v vector in any frame and unit.
/// \return the 3×3 skew-symmetric matrix of v, in the unit of v.
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d S;
    S <<  0.0, -v[2],  v[1],
         v[2],   0.0, -v[0],
        -v[1],  v[0],   0.0;
    return S;
}

/// Rotation matrix of the rotation vector θ (exponential map, Rodrigues formula).
///
/// exp(θ) = I + a S + b S², with a = sin φ / φ and b = (1 − cos φ) / φ². For φ < 1e-4 it uses
/// a = 1 − φ²/6 and b = 1/2 − φ²/24: the omitted terms φ⁴/120 and φ⁴/720 are below 1e-18 there,
/// while the closed form of b loses digits by cancellation.
/// \param theta rotation vector θ [rad].
/// \return the rotation matrix exp(θ) [-], orthogonal with determinant 1.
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

/// Rotation vector of a rotation matrix (logarithmic map), with angle in [0, π].
///
/// Inverse of exp for |θ| ≤ π: exp(log(R)) = R. Eigen::AngleAxisd computes it through a unit
/// quaternion q with angle 2 atan2(|q_v|, |q_w|), which needs no series near 0 and stays accurate
/// near π. At angle π the sign of the returned axis is not unique.
/// \param R rotation matrix [-].
/// \return the rotation vector θ, with |θ| in [0, π] [rad].
/// \pre R is orthogonal with det R = 1 (not checked).
inline Eigen::Vector3d log(const Eigen::Matrix3d& R)
{
    const Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
}

/// Tangent operator T_s(θ) of the exponential map: it maps dθ to the spatial spin of exp(θ).
///
/// d exp(θ) = skew(T_s(θ) dθ) exp(θ), with T_s(θ) = I + a S + b S², a = (1 − cos φ)/φ² and
/// b = (φ − sin φ)/φ³. T_s(0) = I, and T_s is singular at φ = 2π. For φ < 1e-4 it uses
/// a = 1/2 − φ²/24 and b = 1/6 − φ²/120: the omitted terms φ⁴/720 and φ⁴/5040 are below 1e-18
/// there.
/// \param theta rotation vector θ [rad].
/// \return T_s(θ) [-].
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

/// Coefficient α(φ) of T_s⁻¹ = I − S/2 + α S² and the ratio α'(φ)/φ that its derivative needs.
///
/// α(φ) = (1 − (φ/2) cot(φ/2)) / φ². The ratio α'/φ gives ∂α/∂θ = (α'/φ) θᵀ and is regular at
/// φ = 0. For φ < 1e-3 it uses α = 1/12 + φ²/720 + φ⁴/30240 and α'/φ = 1/360 + φ²/7560: the
/// omitted terms φ⁶/1209600 and φ⁴/201600 are below 1e-17 there.
/// Limitation: just above the threshold the closed form of α'/φ loses digits by cancellation
/// (relative error up to about 8e-2 for φ slightly above 1e-3, below 1e-5 from φ = 1e-2). The term
/// it multiplies in tangent_inverse_jacobian scales with φ³, so the error there stays below
/// 1e-12 |m|.
/// \param phi rotation angle φ [rad].
/// \return {α(φ), α'(φ)/φ}, both [-] with φ in radians.
/// \pre 0 ≤ φ < 2π, where cot(φ/2) is finite (not checked); the beam passes |θ̄_I| ≤ π.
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

/// Inverse T_s⁻¹(θ) of the tangent operator of the exponential map: dθ = T_s⁻¹(θ) w for a spin w.
///
/// T_s⁻¹(θ) = I − S/2 + α(φ) S², with α from inverse_coefficients (series for φ < 1e-3).
/// \param theta rotation vector θ [rad].
/// \return T_s⁻¹(θ) [-].
/// \pre |θ| < 2π (not checked).
inline Eigen::Matrix3d tangent_inverse(const Eigen::Vector3d& theta)
{
    const Eigen::Matrix3d S = skew(theta);
    const double alpha = inverse_coefficients(theta.norm())[0];
    return Eigen::Matrix3d::Identity() - 0.5 * S + alpha * S * S;
}

/// Jacobian of θ ↦ T_s⁻ᵀ(θ) m for a fixed vector m.
///
/// With T_s⁻ᵀ(θ) m = m + θ×m/2 + α θ×(θ×m) and ∂α/∂θ = (α'/φ) θᵀ:
/// ∂(T_s⁻ᵀ(θ) m)/∂θ = −skew(m)/2 + (α'/φ) (θ×(θ×m)) θᵀ + α ((θ·m) I + θ mᵀ − 2 m θᵀ).
/// The corotational beam uses it for the variation of n_I = T_s⁻ᵀ(θ̄_I) m̄_I at fixed m̄_I.
/// \param theta rotation vector θ [rad].
/// \param m fixed vector in the frame of θ; in the beam, the local nodal moment m̄_I [F·L].
/// \return the Jacobian ∂(T_s⁻ᵀ(θ) m)/∂θ of θ ↦ T_s⁻ᵀ(θ) m for the fixed vector m, in the unit of
///         m per radian.
/// \pre |θ| < 2π (not checked).
inline Eigen::Matrix3d tangent_inverse_jacobian(const Eigen::Vector3d& theta,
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

}  // namespace detail


/// Geometrically linear beam kinematics: the reference frame is the local frame at every state.
///
/// The local DOFs are u_local = T u, with T the block-diagonal rotation of the reference frame,
/// and the global force and tangent are Tᵀ f_local and Tᵀ K_local T. Rigid rotations are not
/// filtered, so the formulation holds for small rotations only. It keeps no history.
struct SmallRotation {

    /// The local DOFs are linear in the global DOFs; the global tangent needs no internal force.
    static constexpr bool is_linear    = true;
    /// No geometric stiffness: global_tangent ignores the local internal force.
    static constexpr bool has_geometric_stiffness  = false;

    /// No history between steps.
    /// \tparam Dim space dimension, 2 or 3.
    template <std::size_t Dim>
    using State = NoState<Dim>;

    /// Reference frame of the element from the reference positions of its two nodes.
    ///
    /// 2D: e₁ = (x₁ − x₀)/L₀ and e₂ is e₁ turned by +90°.
    /// 3D: e₁ = (x₁ − x₀)/L₀, e₂ = (z × e₁)/|z × e₁| with z the global z axis, and e₃ = e₁ × e₂.
    /// When |e₁·z| > 0.99 (chord within about 8° of z) the global x axis replaces z, which keeps
    /// the norm of the cross product above 0.14. The local axes e₂ and e₃ are the section axes y
    /// and z; no orientation vector is taken.
    /// \tparam Dim space dimension, 2 or 3.
    /// \param x0 reference position of the first node [L].
    /// \param x1 reference position of the second node [L].
    /// \return the frame with rows e₁, e₂ (and e₃ in 3D) and length L₀ = |x₁ − x₀| [L].
    /// \pre x1 ≠ x0 (not checked; a zero length gives non-finite axes).
    template <std::size_t Dim>
    static Axes<Dim> make_axes(
        const Eigen::Vector<double, Dim>& x0,
        const Eigen::Vector<double, Dim>& x1)
    {
        Axes<Dim> fd;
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

    /// Block-diagonal rotation T of the element DOFs from global to local components.
    ///
    /// 2D: T = blkdiag(R, 1, R, 1), since θ_z is the same in both frames.
    /// 3D: T = blkdiag(R, R, R, R) over the translations and rotations of the two nodes.
    /// \tparam Dim space dimension, 2 or 3.
    /// \param R rotation with rows the local axes in global components [-].
    /// \return T, 6×6 in 2D or 12×12 in 3D [-].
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

    /// Kinematics of the small-rotation beam for given global DOFs.
    /// \tparam Dim space dimension, 2 or 3.
    template <std::size_t Dim>
    struct Kinematics {
        static constexpr int n = (Dim == 2) ? 6 : 12;   ///< number of element DOFs
        Axes<Dim> frame;                    ///< reference frame; it does not follow the motion
        Eigen::Vector<double, n> local;     ///< local DOFs T u [L, rad]
        Eigen::Matrix<double, n, n> T;      ///< DOF rotation from global to local components [-]
    };

    /// Local DOFs u_local = T u in the reference frame.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n = 6 (2D) or 12 (3D) entries.
    /// \param frame0 reference frame from make_axes.
    /// \param state unused (no history).
    /// \param x0, x1 unused reference node positions [L].
    /// \param u global element DOFs, node by node [L, rad].
    /// \return the kinematics with frame = frame0, T = transformation(frame0.R) and local = T u.
    template <std::size_t Dim, typename Vector>
    static Kinematics<Dim> evaluate(
        const Axes<Dim>& frame0, const State<Dim>& /*state*/,
        const Eigen::Vector<double, Dim>& /*x0*/, const Eigen::Vector<double, Dim>& /*x1*/,
        const Vector& u)
    {
        Kinematics<Dim> k;
        k.frame = frame0;
        k.T = transformation<Dim>(frame0.R);
        k.local = k.T * u;
        return k;
    }

    /// Global internal force Tᵀ f_local.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n entries.
    /// \param k kinematics from evaluate.
    /// \param f_local local internal force in local DOF order [F, F·L].
    /// \return the global internal force [F, F·L].
    template <std::size_t Dim, typename Vector>
    static auto global_force(const Kinematics<Dim>& k, const Vector& f_local)
    {
        return (k.T.transpose() * f_local).eval();
    }

    /// Global tangent Tᵀ K_local T; the local internal force is not used.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Matrix Eigen matrix of n×n entries.
    /// \tparam Vector Eigen vector of n entries.
    /// \param k kinematics from evaluate.
    /// \param K_local local tangent stiffness in local DOF order.
    /// \param f_local unused.
    /// \return the global tangent stiffness, n×n.
    template <std::size_t Dim, typename Matrix, typename Vector>
    static auto global_tangent(const Kinematics<Dim>& k, const Matrix& K_local,
                               const Vector& /*f_local*/)
    {
        return (k.T.transpose() * K_local * k.T).eval();
    }

    /// No history to update.
    /// \tparam Dim space dimension, 2 or 3.
    /// \tparam Vector Eigen vector of n entries.
    template <std::size_t Dim, typename Vector>
    static void commit(State<Dim>& /*state*/, const Vector& /*u*/) {}
};

static_assert(Formulation<SmallRotation>);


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

static_assert(Formulation<Corotational>);

/// Formulation kind of a beam formulation and its declared support scope for the beam family.
template <typename Policy>
struct BeamKinematicFormulationTraits;

/// The small-rotation beam is a small-strain formulation.
template <>
struct BeamKinematicFormulationTraits<SmallRotation> {
    /// Formulation kind: small strain.
    static constexpr FormulationKind formulation_kind =
        FormulationKind::small_strain;
    /// Declared support scope of this formulation for the beam_1d family.
    static constexpr FamilyFormulationAuditScope audit_scope =
        canonical_family_formulation_audit_scope(
            ElementFamilyKind::beam_1d,
            formulation_kind);
};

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

/// Registers SmallRotation as a kinematic formulation of the beam_1d element family.
template <>
struct FamilyKinematicPolicyAuditTraits<ElementFamilyKind::beam_1d, beam::SmallRotation> {
    /// The formulation can be used with the beam_1d family.
    static constexpr bool available = true;
    /// Declared support scope, taken from BeamKinematicFormulationTraits.
    static constexpr FamilyFormulationAuditScope audit_scope =
        beam::BeamKinematicFormulationTraits<beam::SmallRotation>::audit_scope;
};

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

#endif // FALL_N_BEAM_KINEMATIC_POLICY_HH
