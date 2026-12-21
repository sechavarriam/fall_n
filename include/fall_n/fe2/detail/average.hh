// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Section resultants of a continuum local block estimated from its average stress:
/// fe2::detail::HomogenizedSection, the rotation fe2::detail::rotate_stress of a Voigt stress to
/// the beam frame, and fe2::detail::average_section. A uniform-stress estimate, not the
/// integral of the stress field. Average stress after
/// [Hill1963_ElasticPropertiesReinforcedSolids].

#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/fe2/Coordinator.hh> // LocalDomain
#include <fall_n/fe2/SolveReport.hh>

namespace fall_n::fe2::detail {

/// Section resultants and effective moduli of a rectangular local block, beam frame.
///
/// The rectangle has width b and height h. In a block placed by mesh::BoxSpec::along with the
/// beam y axis as reference direction, the width runs along the beam z axis and the height along
/// the beam y axis. Torsion is not estimated.
struct HomogenizedSection {
    /// Effective modulus E_eff of SolveReport, ⟨σ⟩₀/⟨ε⟩₀ of the averaged Voigt components 0 in
    /// the global frame [F/L²]; 0 when the average strain component vanishes.
    double E_eff{0.0};

    /// Effective shear modulus G_eff of SolveReport, ⟨σ⟩₅/⟨ε⟩₅ of the averaged Voigt
    /// components 5 (xy) in the global frame [F/L²]; 0 when the average strain vanishes.
    double G_eff{0.0};

    double N{0};  ///< axial force N = A ⟨σ_xx⟩ in the beam frame [F]
    double My{0}; ///< moment M_y = E_eff I_y() κ_y of face_a [F·L], an elastic estimate
    double Mz{0}; ///< moment M_z = E_eff I_z() κ_z of face_a [F·L], an elastic estimate
    double Vy{0}; ///< shear force V_y = A ⟨τ_xy⟩ in the beam frame [F]
    double Vz{0}; ///< shear force V_z = A ⟨τ_xz⟩ in the beam frame [F]

    double width{0};  ///< width b of the rectangle [L]
    double height{0}; ///< height h of the rectangle [L]

    /// Area A = b h [L²].
    double area() const noexcept { return width * height; }
    /// Second moment b h³/12 about the axis of the rectangle parallel to its width [L⁴].
    double I_y() const noexcept { return width * height * height * height / 12.0; }
    /// Second moment h b³/12 about the axis of the rectangle parallel to its height [L⁴].
    double I_z() const noexcept { return height * width * width * width / 12.0; }
};

/// Voigt stress rotated from the global frame to the beam frame, σ_local = R σ Rᵀ.
///
/// Both vectors use the order [σ_xx, σ_yy, σ_zz, τ_yz, τ_xz, τ_xy]; in the result index 0 is the
/// beam axis. R is the beam rotation with R v_global = v_local (rows are the local axes in
/// global components), as SectionKinematics::R.
///
/// \param sig_global  stress in the global frame [F/L²]
/// \param R           rotation from global to beam-local components [-]
/// \return the stress in the beam frame [F/L²]
inline Eigen::Vector<double, 6> rotate_stress(const Eigen::Vector<double, 6>& sig_global,
                                              const Eigen::Matrix3d& R)
{
    // Symmetric tensor from the Voigt vector [xx, yy, zz, yz, xz, xy].
    Eigen::Matrix3d S_g;
    // clang-format off: one matrix row per line
    S_g <<  sig_global[0], sig_global[5], sig_global[4],
            sig_global[5], sig_global[1], sig_global[3],
            sig_global[4], sig_global[3], sig_global[2];
    // clang-format on

    // Transform: S_local = R · S_g · Rᵀ
    const Eigen::Matrix3d S_l = R * S_g * R.transpose();

    // Repack into Voigt ordering
    Eigen::Vector<double, 6> sig_local;
    sig_local[0] = S_l(0, 0); // σ_11 (axial)
    sig_local[1] = S_l(1, 1);
    sig_local[2] = S_l(2, 2);
    sig_local[3] = S_l(1, 2); // τ_23 = τ_yz_local
    sig_local[4] = S_l(0, 2); // τ_13 = τ_xz_local
    sig_local[5] = S_l(0, 1); // τ_12 = τ_xy_local

    return sig_local;
}

/// Section resultants of a local block from its average stress, under a uniform-stress estimate.
///
/// With ⟨σ⟩ = SolveReport::avg_stress rotated to the frame R of face_a,
///   N = A ⟨σ_xx⟩,  V_y = A ⟨τ_xy⟩,  V_z = A ⟨τ_xz⟩,
///   M_y = E_eff I_y() κ_y,  M_z = E_eff I_z() κ_z  (κ of face_a; 0 when E_eff ≤ 0).
/// The moments are elastic estimates from the macro curvature, not integrals of the local
/// stress. Deviation from the stress resultants N = ∫σ dA, M_y = −∫σ z dA,
/// M_z = ∫σ y dA [Spacone1996_FibreBeamColumnModel]: a uniform stress gives no moment, so the
/// moments are replaced by E_eff I κ. In a block placed by mesh::BoxSpec::along (width along
/// the beam z axis), the second moment that pairs with κ_y is ∫z² dA = h b³/12 = I_z(), so the
/// pairing of I_y() with κ_y holds only for b = h.
///
/// \param result  solve report of the local model, with avg_stress, E_eff and G_eff
/// \param sub     block of the local model; its face_a gives R, κ_y and κ_z
/// \param width   width b of the rectangle [L]
/// \param height  height h of the rectangle [L]
/// \return the resultants and the copied moduli; T is not estimated
inline HomogenizedSection
average_section(const SolveReport& result, const LocalDomain& sub, double width, double height)
{
    HomogenizedSection hs;
    hs.E_eff = result.E_eff;
    hs.G_eff = result.G_eff;
    hs.width = width;
    hs.height = height;

    // Rotation matrix from the local model's end-A kinematics
    const Eigen::Matrix3d& R = sub.face_a.R;

    // Project global average stress to beam local frame
    const Eigen::Vector<double, 6> sig_local = rotate_stress(result.avg_stress, R);

    // Section resultants using uniform-stress assumption
    const double A = hs.area();
    hs.N = A * sig_local[0];  // N  = A · σ_axial
    hs.Vy = A * sig_local[5]; // V_y = A · τ_xy
    hs.Vz = A * sig_local[4]; // V_z = A · τ_xz

    // Bending moments: M = E_eff · I · κ (using SectionKinematics curvatures)
    if (hs.E_eff > 0.0) {
        hs.My = hs.E_eff * hs.I_y() * sub.face_a.kappa_y;
        hs.Mz = hs.E_eff * hs.I_z() * sub.face_a.kappa_z;
    }

    return hs;
}

} // namespace fall_n::fe2::detail
