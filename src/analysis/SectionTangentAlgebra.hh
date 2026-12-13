#ifndef FALL_N_SRC_ANALYSIS_SECTION_TANGENT_ALGEBRA_HH
#define FALL_N_SRC_ANALYSIS_SECTION_TANGENT_ALGEBRA_HH

// Operations on the 6 x 6 section tangent that the two-scale coupling hands to
// the macro beam: symmetric part and spectral floor of the symmetric part.
//
// Both evaluate into new matrices. Written in place (T = 0.5 * (T + Tᵀ)), the
// lazy Eigen expression reads T(j,i) after it has been overwritten and leaves
// 0.75 T(i,j) + 0.25 T(j,i) in the upper triangle, a matrix that is not
// symmetric; the same happens to a spectral correction assembled from `auto`
// expressions over the matrix being assigned.

#include <algorithm>

#include <Eigen/Dense>

namespace fall_n {

using SectionTangent = Eigen::Matrix<double, 6, 6>;

/// Symmetric part (T + Tᵀ)/2.
[[nodiscard]] inline SectionTangent symmetric_part(const SectionTangent& T)
{
    SectionTangent sym = 0.5 * (T + T.transpose());
    return sym;
}

/// T with the eigenvalues of its symmetric part limited below and its skew
/// part kept. With s = max(|λ|max, ‖T‖/6, 1), negative eigenvalues below
/// −negative_ratio·s are raised to it and non-negative eigenvalues below
/// positive_ratio·s are raised to it. Returns T unchanged if the
/// eigensolver fails.
[[nodiscard]] inline SectionTangent floor_spectrum(const SectionTangent& T,
                                                   double negative_ratio,
                                                   double positive_ratio)
{
    const SectionTangent sym = symmetric_part(T);
    const SectionTangent skew = 0.5 * (T - T.transpose());
    Eigen::SelfAdjointEigenSolver<SectionTangent> eig(sym);
    if (eig.info() != Eigen::Success)
        return T;

    Eigen::Vector<double, 6> values = eig.eigenvalues();
    const double scale = std::max({values.cwiseAbs().maxCoeff(), T.norm() / 6.0, 1.0});
    const double negative_floor = -std::max(0.0, negative_ratio) * scale;
    const double positive_floor = std::max(0.0, positive_ratio) * scale;
    for (int k = 0; k < values.size(); ++k) {
        if (values[k] < negative_floor)
            values[k] = negative_floor;
        else if (values[k] >= 0.0 && values[k] < positive_floor)
            values[k] = positive_floor;
    }
    SectionTangent floored =
        eig.eigenvectors() * values.asDiagonal() * eig.eigenvectors().transpose() + skew;
    return floored;
}

}  // namespace fall_n

#endif // FALL_N_SRC_ANALYSIS_SECTION_TANGENT_ALGEBRA_HH
