#ifndef FALL_N_SRC_ANALYSIS_SECTION_TANGENT_ALGEBRA_HH
#define FALL_N_SRC_ANALYSIS_SECTION_TANGENT_ALGEBRA_HH

// Operations on the 6 x 6 section tangent that the two-scale coupling hands to
// the macro beam: symmetric part and spectral floor of the symmetric part.
//
// The section tangent maps generalized strains (ε, κ_y, κ_z, γ_y, γ_z, φ') to
// work-conjugate resultants (N, M_y, M_z, V_y, V_z, T): its entries carry
// different units (force, force·length, force·length²). The spectral floor
// therefore acts on the scaled tangent T̃ = D^-1/2 T D^-1/2, with D a diagonal
// of reference stiffnesses of the components (strain_scale). Because every
// product resultant × strain has the units of energy per length, T̃ has no
// units, and the floor gives the same result in any consistent unit system.
//
// Both evaluate into new matrices. Written in place (T = 0.5 * (T + Tᵀ)), the
// lazy Eigen expression reads T(j,i) after it has been overwritten and leaves
// 0.75 T(i,j) + 0.25 T(j,i) in the upper triangle, a matrix that is not
// symmetric; the same happens to a spectral correction assembled from `auto`
// expressions over the matrix being assigned.

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace fall_n::fe2 {

using SectionTangent = Eigen::Matrix<double, 6, 6>;
using StrainScale = Eigen::Vector<double, 6>;

/// Symmetric part (T + Tᵀ)/2.
[[nodiscard]] inline SectionTangent symmetric_part(const SectionTangent& T)
{
    SectionTangent sym = 0.5 * (T + T.transpose());
    return sym;
}

/// Reference stiffness of each generalized strain: |T_ii|, or 1 where T_ii is
/// zero or not finite (that component is then left unscaled).
[[nodiscard]] inline StrainScale strain_scale(const SectionTangent& T)
{
    StrainScale d;
    for (int i = 0; i < 6; ++i) {
        const double v = std::abs(T(i, i));
        d[i] = (std::isfinite(v) && v > 0.0) ? v : 1.0;
    }
    return d;
}

/// T with the eigenvalues of the symmetric part of the scaled tangent
/// T̃ = D^-1/2 T D^-1/2 (D = diag(scale)) limited below, and its skew part
/// kept. With s = max(|λ̃|max, ‖T̃‖/6, 1), negative eigenvalues below
/// −negative_ratio·s are raised to it and non-negative eigenvalues below
/// positive_ratio·s are raised to it; the result is D^1/2 T̃' D^1/2. An eigenvalue within
/// 64 ε s of zero counts as zero whatever the sign the eigensolver rounds it to, so a
/// singular symmetric part is raised to the positive floor on every platform. With
/// `scale` the stiffnesses of the components at the start of the coupling,
/// the floor keeps every scaled eigenvalue above a fraction of that start.
/// Returns T unchanged if the eigensolver fails.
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

}  // namespace fall_n::fe2

#endif // FALL_N_SRC_ANALYSIS_SECTION_TANGENT_ALGEBRA_HH
