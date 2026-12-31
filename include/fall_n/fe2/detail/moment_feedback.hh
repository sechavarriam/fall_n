// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Feedback of a local model through its moments (fe2::Upscaling::moments): the partial inversion
/// of a section tangent that leaves the axial and shear forces to the law of the macro section.

#include <array>
#include <cmath>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

namespace fall_n::fe2::detail {

/// Smallest eigenvalue of the scaled force block of a section tangent when it is inverted [-].
inline constexpr double force_block_floor = 1.0e-3;

/// Response of a section that takes its moments from a local model, in the form of
/// elem::ImposedResponse: with the resultants s₀ and the strain e₀ of the local response,
/// s(e) = s₀ + G (s_law(e) − s₀) + A (e − e₀).
struct MomentFeedback {
    /// A: the tangent S = D_MM − D_MF D_FF⁻¹ D_FM in the rows and columns of the moments, and zero
    /// elsewhere.
    Eigen::Matrix<double, 6, 6> tangent{Eigen::Matrix<double, 6, 6>::Zero()};
    /// G: the identity in the rows of the forces, and C = D_MF D_FF⁻¹ in the rows of the moments
    /// and the columns of the forces.
    Eigen::Matrix<double, 6, 6> law_share{Eigen::Matrix<double, 6, 6>::Zero()};
};

/// Partial inversion of a section tangent about its forces N, V_y and V_z.
///
/// D_FF is symmetrized and scaled by w_i = |D₀,ii|^{−1/2}, with D₀ the tangent of the virgin
/// section, so that its eigenvalues have no units and are 1 for that section without coupling.
/// Those below `floor` are raised to it, which bounds the inverse when the block has lost its
/// axial or shear stiffness. A force without stiffness in D₀ is left out of the inverse. D_MF and
/// D_FM enter as they are, so S is not symmetric in general.
///
/// \param D      homogenized section tangent, in the order [N, M_y, M_z, V_y, V_z, T]
/// \param D0     tangent of the virgin macro section, in the same order
/// \param floor  smallest eigenvalue of the scaled force block [-]
[[nodiscard]] inline MomentFeedback moment_feedback(const Eigen::Matrix<double, 6, 6>& D,
                                                    const Eigen::Matrix<double, 6, 6>& D0,
                                                    double floor = force_block_floor)
{
    constexpr std::array<int, 3> force{0, 3, 4};
    constexpr std::array<int, 3> moment{1, 2, 5};

    Eigen::Vector3d weight = Eigen::Vector3d::Zero();
    for (int i = 0; i < 3; ++i) {
        const double stiffness = std::abs(D0(force[i], force[i]));
        if (stiffness > 0.0) {
            weight[i] = 1.0 / std::sqrt(stiffness);
        }
    }
    const Eigen::Matrix3d D_FF = D(force, force);
    const Eigen::Matrix3d D_FM = D(force, moment);
    const Eigen::Matrix3d D_MF = D(moment, force);
    const Eigen::Matrix3d symmetric = 0.5 * (D_FF + D_FF.transpose());
    const Eigen::Matrix3d scaled = weight.asDiagonal() * symmetric * weight.asDiagonal();

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum{scaled};
    const Eigen::Vector3d inverse = spectrum.eigenvalues().cwiseMax(floor).cwiseInverse();
    const Eigen::Matrix3d basis = weight.asDiagonal() * spectrum.eigenvectors();
    const Eigen::Matrix3d C = D_MF * (basis * inverse.asDiagonal() * basis.transpose());

    MomentFeedback feedback;
    feedback.tangent(moment, moment) = D(moment, moment) - C * D_FM;
    feedback.law_share(moment, force) = C;
    for (const int i : force) {
        feedback.law_share(i, i) = 1.0;
    }
    return feedback;
}

} // namespace fall_n::fe2::detail
