// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Kinematics of a crack surface point: xfem::Jump splits a displacement jump ⟦u⟧ into the
/// normal opening δ_n and the slip δ_t, effective_separation gives the mixed-mode separation
/// that drives the cohesive law, and band_opening turns a crack-band strain into an
/// opening in millimetres [BazantOh1983_CrackBandConcrete].

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

#include <fall_n/Error.hh>

namespace fall_n::xfem {

/// Displacement jump ⟦u⟧ at a crack point, split along a unit normal n: ⟦u⟧ = δ_n n + δ_t.
struct Jump {
    /// n, unit normal of the crack [-].
    Eigen::Vector3d normal = Eigen::Vector3d::UnitX();
    /// ⟦u⟧ = u⁺ − u⁻, displacement of the side n points to minus that of the other side [L].
    Eigen::Vector3d value = Eigen::Vector3d::Zero();
    /// δ_n = n · ⟦u⟧, the signed normal opening [L], negative when the faces interpenetrate.
    double opening{0.0};
    /// δ_t = ⟦u⟧ − δ_n n, the tangential jump vector (not its norm) [L].
    Eigen::Vector3d slip = Eigen::Vector3d::Zero();
};

} // namespace fall_n::xfem

namespace fall_n::xfem::detail {

/// n/|n| for a crack normal n of any non-zero length.
///
/// \throws fall_n::Error of kind input when |n| ≤ 10⁻¹⁴
[[nodiscard]] inline Eigen::Vector3d unit_normal(const Eigen::Vector3d& crack_normal)
{
    const double n_norm = crack_normal.norm();
    if (n_norm <= 1.0e-14) {
        throw Error{
            ErrorKind::input,
            "fall_n::xfem::detail::unit_normal: Crack kinematics requires a non-zero normal."};
    }
    return crack_normal / n_norm;
}

} // namespace fall_n::xfem::detail

namespace fall_n::xfem {

/// Splits ⟦u⟧ into the opening δ_n and the slip δ_t along the normalized `crack_normal`.
///
/// \param crack_normal  normal direction, of any non-zero length
/// \param jump          ⟦u⟧ [L]
/// \throws fall_n::Error of kind input when |crack_normal| ≤ 10⁻¹⁴
[[nodiscard]] inline Jump split_jump(const Eigen::Vector3d& crack_normal,
                                     const Eigen::Vector3d& jump)
{
    Jump out{};
    out.normal = detail::unit_normal(crack_normal);
    out.value = jump;
    out.opening = out.normal.dot(jump);
    out.slip = jump - out.opening * out.normal;
    return out;
}

/// Effective mixed-mode separation δ_eff = √(⟨δ_n⟩² + β² |δ_t|²) [L].
///
/// ⟨·⟩ is the Macaulay bracket, so a closing crack (δ_n < 0) adds no separation. A larger β
/// weights the slip more against the opening. This is the effective opening of the mixed-mode
/// cohesive law of Camacho and Ortiz (1996), and the cohesive law drives its damage with it.
///
/// \param normal_opening      δ_n [L]
/// \param tangential_jump     δ_t, the slip vector [L]
/// \param mode_mixity_weight  β [-], ≥ 0 (not checked here, the cohesive law checks it)
[[nodiscard]] inline double effective_separation(double normal_opening,
                                                 const Eigen::Vector3d& tangential_jump,
                                                 double mode_mixity_weight)
{
    const double opening = std::max(normal_opening, 0.0);
    const double slip = tangential_jump.norm();
    return std::sqrt(opening * opening + mode_mixity_weight * mode_mixity_weight * slip * slip);
}

/// Crack opening w = ⟨ε_cr⟩ h of a crack band of width h, in millimetres
/// [BazantOh1983_CrackBandConcrete].
///
/// The band width and the result are in mm, whereas the cohesive law of this namespace works
/// in the length unit of the model (m in the RC models). A mix-up of the two is a factor 1000.
/// A negative strain or width counts as 0.
///
/// \param equivalent_crack_strain    ε_cr, crack strain of the band [-]
/// \param characteristic_length_mm   h, band width [mm]
/// \return w [mm]
[[nodiscard]] inline double band_opening(double equivalent_crack_strain,
                                         double characteristic_length_mm) noexcept
{
    return std::max(equivalent_crack_strain, 0.0) * std::max(characteristic_length_mm, 0.0);
}

} // namespace fall_n::xfem
