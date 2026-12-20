// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// SO(3) maps of the 3D corotational beam, in namespace kin::beam::detail: skew, exp and log,
/// the tangent operator T_s (tangent), its inverse (inverse_coefficients, tangent_inverse) and
/// the Jacobian of θ ↦ T_s⁻ᵀ(θ) m (tangent_inverse_jacobian).

#include <array>
#include <cmath>

#include <Eigen/Dense>

/// SO(3) helpers of the 3D corotational beam.
///
/// θ is a rotation vector with angle φ = |θ| [rad] about the axis θ/φ, and S = skew(θ). exp maps θ
/// to its rotation matrix and log is its inverse for φ ≤ π. tangent(θ) is T_s(θ), defined by
/// d exp(θ) = skew(T_s(θ) dθ) exp(θ): it maps a variation of θ to the spatial spin of exp(θ).
/// The closed forms of exp, tangent and inverse_coefficients divide by powers of φ, so below a
/// threshold each of them uses a Taylor series.
namespace fall_n::kin::beam::detail {

/// Skew-symmetric matrix of v (hat map): skew(v) w = v × w for every w.
/// \param v vector in any frame and unit.
/// \return the 3×3 skew-symmetric matrix of v, in the unit of v.
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d S;
    // clang-format off: one matrix row per line
    S <<  0.0, -v[2],  v[1],
         v[2],   0.0, -v[0],
        -v[1],  v[0],   0.0;
    // clang-format on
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
    double a, b; // R = I + a S + b S²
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
    double a, b; // T_s = I + a S + b S²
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
        return {1.0 / 12.0 + p2 / 720.0 + p2 * p2 / 30240.0, 1.0 / 360.0 + p2 / 7560.0};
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
    const Eigen::Vector3d ttm = theta * tm - phi * phi * m; // θ×(θ×m)
    return -0.5 * skew(m) + dalpha_phi * ttm * theta.transpose() +
           alpha * (tm * Eigen::Matrix3d::Identity() + theta * m.transpose() -
                    2.0 * m * theta.transpose());
}

} // namespace fall_n::kin::beam::detail
