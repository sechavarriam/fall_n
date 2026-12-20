// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Operations on the 6 × 6 section tangent D that the two-scale coupling hands to the macro
/// beam: its symmetric part (symmetric_part), the reference stiffness of each generalized strain
/// (strain_scale) and a spectral floor of the symmetric part of the scaled tangent
/// Λ^-1/2 D Λ^-1/2 (floor_spectrum), which gives the same result in any consistent unit system.
/// SectionTangent and StrainScale name the operand types [GolubVanLoan2013_MatrixComputations].

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace fall_n::fe2 {

/// Section tangent D = ∂s/∂e, a 6 × 6 matrix.
///
/// Columns follow the generalized strains e = [ε, κ_y, κ_z, γ_y, γ_z, φ'] ([-] for ε and γ,
/// [1/L] for the curvatures κ and the twist rate φ'); rows follow the work-conjugate resultants
/// s = [N, M_y, M_z, V_y, V_z, M_x] ([F] for forces, [F·L] for moments, M_x the torque). The
/// entries therefore carry the units [F], [F·L] or [F·L²].
using SectionTangent = Eigen::Matrix<double, 6, 6>;

/// Reference stiffness d_i of each generalized strain, the diagonal of Λ = diag(d).
///
/// d_i carries the units of D_ii: [F] for ε, γ_y and γ_z, [F·L²] for κ_y, κ_z and φ'. Every
/// product resultant × strain has the units of energy per length, so Λ^-1/2 D Λ^-1/2 has no
/// units.
using StrainScale = Eigen::Vector<double, 6>;

/// Symmetric part ½(D + Dᵀ) of a section tangent, evaluated into a separate matrix.
///
/// Written in place (D = 0.5 * (D + Dᵀ)), the lazy Eigen expression reads D(j,i) after it has
/// been overwritten and leaves 0.75 D(i,j) + 0.25 D(j,i) in the upper triangle, a matrix that
/// is not symmetric. The local result matrix avoids that aliasing.
///
/// \param T  section tangent D [F], [F·L], [F·L²]
/// \return ½(D + Dᵀ), symmetric, in the units of D
[[nodiscard]] inline SectionTangent symmetric_part(const SectionTangent& T)
{
    SectionTangent sym = 0.5 * (T + T.transpose());
    return sym;
}

/// Reference stiffness of each generalized strain read from the diagonal of a section tangent.
///
/// d_i = |D_ii|, or d_i = 1 where D_ii is zero or not finite; a component with d_i = 1 is left
/// unscaled by floor_spectrum. Taken at the start of the coupling, d makes the spectral floor
/// relative to the initial stiffness of each component.
///
/// \param T  section tangent D
/// \return d, every entry positive and finite, in the units of D_ii ([F] or [F·L²])
[[nodiscard]] inline StrainScale strain_scale(const SectionTangent& T)
{
    StrainScale d;
    for (int i = 0; i < 6; ++i) {
        const double v = std::abs(T(i, i));
        d[i] = (std::isfinite(v) && v > 0.0) ? v : 1.0;
    }
    return d;
}

/// Section tangent with the eigenvalues of the symmetric part of its scaled form floored below.
///
/// With Λ = diag(scale), the scaled tangent D̃ = Λ^-1/2 D Λ^-1/2 has no units. Its symmetric
/// part is decomposed as sym D̃ = Σ_k λ_k v_k v_kᵀ [GolubVanLoan2013_MatrixComputations] and,
/// with r_n = max(0, negative_ratio), r_p = max(0, positive_ratio), ε the machine epsilon and
///
///     s = max(max_k |λ_k|, ‖D̃‖_F / 6, 1),
///
/// each eigenvalue becomes
///
///     λ'_k = −r_n s   if λ_k < −r_n s,
///     λ'_k =  r_p s   if −64 ε s ≤ λ_k < r_p s,
///     λ'_k =  λ_k     otherwise.
///
/// The result is Λ^1/2 (Σ_k λ'_k v_k v_kᵀ) Λ^1/2 + ½(D − Dᵀ): the skew part of D is kept. A
/// negative eigenvalue between −r_n s and −64 ε s is kept as it is, so the result may be
/// indefinite. The band of 64 ε s counts an eigenvalue within a few rounding units of zero as
/// zero whatever sign the eigensolver gives it, so a singular symmetric part is raised to the
/// positive floor on every platform. The floor s ≥ 1 refers to the reference stiffness: with
/// `scale` the stiffnesses of the components at the start of the coupling, every scaled
/// eigenvalue stays above a fraction of that start. The matrices are built as separate
/// objects, never as `auto` expressions over the matrix being assigned (see symmetric_part).
///
/// \param T               section tangent D [F], [F·L], [F·L²]
/// \param scale           reference stiffnesses d (StrainScale), in the units of D_ii
/// \param negative_ratio  r_n, depth of the negative floor relative to s [-]; negative values
///                        count as 0
/// \param positive_ratio  r_p, height of the positive floor relative to s [-]; negative values
///                        count as 0
/// \return the floored tangent, in the units of D; D unchanged if the eigensolver fails
/// \pre every entry of `scale` is positive and finite (not checked)
[[nodiscard]] inline SectionTangent floor_spectrum(const SectionTangent& T,
                                                   const StrainScale& scale,
                                                   double negative_ratio,
                                                   double positive_ratio)
{
    const StrainScale root = scale.cwiseSqrt();
    const SectionTangent Ts =
        root.cwiseInverse().asDiagonal() * T * root.cwiseInverse().asDiagonal();
    const SectionTangent sym = symmetric_part(Ts);
    const SectionTangent skew = 0.5 * (T - T.transpose());
    Eigen::SelfAdjointEigenSolver<SectionTangent> eig(sym);
    if (eig.info() != Eigen::Success)
        return T;

    Eigen::Vector<double, 6> values = eig.eigenvalues();
    const double s = std::max({values.cwiseAbs().maxCoeff(), Ts.norm() / 6.0, 1.0});
    const double negative_floor = -std::max(0.0, negative_ratio) * s;
    const double positive_floor = std::max(0.0, positive_ratio) * s;
    const double zero_tol = 64.0 * std::numeric_limits<double>::epsilon() * s;
    for (int k = 0; k < values.size(); ++k) {
        if (values[k] < negative_floor)
            values[k] = negative_floor;
        else if (values[k] >= -zero_tol && values[k] < positive_floor)
            values[k] = positive_floor;
    }
    const SectionTangent floored_sym =
        eig.eigenvectors() * values.asDiagonal() * eig.eigenvectors().transpose();
    SectionTangent floored = root.asDiagonal() * floored_sym * root.asDiagonal() + skew;
    return floored;
}

} // namespace fall_n::fe2
