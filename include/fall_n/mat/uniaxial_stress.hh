// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Uniaxial stress of a 3D material point: mat::uniaxial_stress solves the five strain
/// components other than ε_xx that make their stresses vanish, by Newton's method on the
/// tangent of the point, and returns the strain, σ_xx and the condensed tangent dσ_xx/dε_xx in
/// a mat::UniaxialReport. It evaluates the point and commits nothing.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <format>

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/mat/Strain.hh>

namespace fall_n::mat {

/// A 3D material point in uniaxial stress along x at one axial strain, as uniaxial_stress
/// returns it.
struct UniaxialReport {
    /// Strain (ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy) [-] whose last five components make σ_yy,
    /// σ_zz, τ_yz, τ_xz and τ_xy vanish.
    Strain<6> strain{};
    /// Axial stress σ_xx at strain [F/L²].
    double stress{0.0};
    /// Tangent dσ_xx/dε_xx with the other five stresses held at zero,
    /// D_xx − D_xl D_ll⁻¹ D_lx at strain, l the five other components [F/L²].
    double tangent{0.0};
    /// Newton corrections applied [-].
    int num_iter{0};
};

/// Strain, axial stress and condensed tangent of a 3D material point in uniaxial stress along x.
///
/// The axial strain ε_xx is given; the other five components ε_l start from those of guess
/// and follow Newton's method on the stresses σ_l = (σ_yy, σ_zz, τ_yz, τ_xz, τ_xy),
///
///     Δε_l = −D_ll⁻¹ σ_l,
///
/// with D_ll the 5 × 5 block of the tangent of the point. A correction that does not reduce
/// max|σ_l| is halved, at most 30 times. The iteration stops when max|σ_l| ≤ 10⁻¹² s, with the
/// stress scale s = max(|σ_xx|, D_xx max|ε|), at most 100 corrections. The point is evaluated
/// from its committed state and not changed, so a strain path is driven by committing
/// report.strain after each call and passing it as the guess of the next one. With a tangent
/// that is not dσ/dε (the secant of mat::KoBathe3D by default) the iteration converges more
/// slowly, and the returned tangent is the condensed form of that tangent.
///
/// \code
/// mat::Strain<6> strain{};
/// for (const double eps_xx : path) {
///     const auto report = mat::uniaxial_stress(point, eps_xx, strain);
///     point.commit(report.strain);
///     strain = report.strain;
/// }
/// \endcode
///
/// \tparam MaterialType  3D material point or law whose const stress(ε) and tangent(ε) take a
///                       Strain<6>, such as Material<mat::Solid3D> or mat::KoBathe3D (checked)
/// \param point   the point, read only
/// \param eps_xx  axial strain ε_xx [-]
/// \param guess   strain whose last five components start the iteration [-]; zero by default,
///                the strain of the previous step along a path
/// \return the strain, σ_xx, the condensed tangent and the number of corrections
/// \throws fall_n::DomainError when no correction reduces max|σ_l|, a correction is not finite,
///         or the iteration does not converge
template <typename MaterialType>
    requires requires(const MaterialType& point, const Strain<6>& eps) {
        { point.stress(eps)[0] } -> std::convertible_to<double>;
        { point.tangent(eps) } -> std::convertible_to<Eigen::Matrix<double, 6, 6>>;
    }
[[nodiscard]] UniaxialReport
uniaxial_stress(const MaterialType& point, double eps_xx, const Strain<6>& guess = {})
{
    using Vector6 = Eigen::Vector<double, 6>;
    constexpr int max_iter = 100;
    constexpr int max_halvings = 30;
    constexpr double rtol = 1.0e-12;

    const auto strain_of = [](const Vector6& eps) {
        Strain<6> strain;
        strain.set_components(eps);
        return strain;
    };
    const auto stress_at = [&](const Vector6& eps) {
        const auto sigma = point.stress(strain_of(eps));
        Vector6 out;
        for (int i = 0; i < 6; ++i)
            out[i] = sigma[static_cast<std::size_t>(i)];
        return out;
    };
    const auto lateral_norm = [](const Vector6& sigma) {
        return sigma.tail<5>().cwiseAbs().maxCoeff();
    };

    Vector6 eps = guess.components();
    eps[0] = eps_xx;
    Vector6 sigma = stress_at(eps);
    Eigen::Matrix<double, 6, 6> D = point.tangent(strain_of(eps));
    int num_iter = 0;
    while (true) {
        const double scale =
            std::max(std::abs(sigma[0]), std::abs(D(0, 0)) * eps.cwiseAbs().maxCoeff());
        const double residual = lateral_norm(sigma);
        if (residual <= rtol * scale)
            break;
        if (num_iter == max_iter) {
            throw DomainError{std::format(
                "fall_n::mat::uniaxial_stress: no convergence in {} corrections at eps_xx = {}, "
                "max lateral stress {:.3e} against the scale {:.3e}",
                max_iter, eps_xx, residual, scale)};
        }

        const Eigen::Vector<double, 5> step =
            -D.bottomRightCorner<5, 5>().fullPivLu().solve(sigma.tail<5>());
        if (!step.allFinite()) {
            throw DomainError{std::format(
                "fall_n::mat::uniaxial_stress: the lateral tangent is singular at eps_xx = {}",
                eps_xx)};
        }
        double factor = 1.0;
        Vector6 trial = eps;
        Vector6 trial_sigma;
        int halvings = 0;
        for (; halvings <= max_halvings; ++halvings, factor *= 0.5) {
            trial.tail<5>() = eps.tail<5>() + factor * step;
            trial_sigma = stress_at(trial);
            if (lateral_norm(trial_sigma) < residual)
                break;
        }
        if (halvings > max_halvings) {
            throw DomainError{std::format(
                "fall_n::mat::uniaxial_stress: no correction reduces the lateral stress {:.3e} "
                "at eps_xx = {}",
                residual, eps_xx)};
        }
        eps = trial;
        sigma = trial_sigma;
        D = point.tangent(strain_of(eps));
        ++num_iter;
    }

    const Eigen::Vector<double, 5> coupling =
        D.bottomRightCorner<5, 5>().partialPivLu().solve(D.col(0).tail<5>());
    return {.strain = strain_of(eps),
            .stress = sigma[0],
            .tangent = D(0, 0) - D.block<1, 5>(0, 1).dot(coupling),
            .num_iter = num_iter};
}

} // namespace fall_n::mat
