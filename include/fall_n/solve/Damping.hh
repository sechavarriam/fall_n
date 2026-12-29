// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Viscous damping of DynamicAnalysis: solve::Damping, the callable that fills the damping
/// matrix C from the mass matrix M and a stiffness matrix K, the Rayleigh damping
/// solve::Rayleigh with its modal coefficients from solve::RayleighTarget, and the factories
/// mass_proportional, stiffness_proportional and none. DynamicAnalysis passes its initial
/// stiffness K_0, so Rayleigh damping is C = a₀ M + a₁ K_0 [bathe2014_FiniteElementProcedures].

#include <cmath>
#include <functional>
#include <optional>
#include <petsc.h>

#include <fall_n/petsc/check.hh>

namespace fall_n::solve {

/// Callable that fills the damping matrix: damping(M, K, C) writes C from M and K.
///
/// It is the physical damping of a model (Model::set_damping). DynamicAnalysis lends its mass
/// matrix M and its initial stiffness K_0 as K to the model once in setup(), and again in
/// refresh_mass_terms(), and the model calls it with a zeroed matrix C (Model::assemble_C). C
/// stays constant during the time integration. A model without damping has no C, and the
/// residual and Jacobian have no C terms. Any callable with this signature may build C, for
/// example a modal damping matrix.
///
/// Arguments: M the assembled mass matrix, K the assembled stiffness matrix and C the output
/// matrix, all with the layout of the DM of the model and owned by the caller.
using Damping = std::function<void(Mat M, Mat K, Mat C)>;

/// Circular frequencies and damping ratios that the coefficients of Rayleigh::modal match.
///
/// The fields follow the order of use: the two frequencies, the ratio at the first one and,
/// when it differs, the ratio at the second one, for example
/// {.omega1 = 2.0, .omega2 = 20.0, .ratio = 0.05}.
struct RayleighTarget {
    /// First target circular frequency ω₁ [rad/T]; 0 by default.
    double omega1{0.0};
    /// Second target circular frequency ω₂ [rad/T]; 0 by default.
    double omega2{0.0};
    /// Damping ratio ξ₁ at ω₁, fraction of critical [-]; 0 by default.
    double ratio{0.0};
    /// Damping ratio ξ₂ at ω₂ [-]; empty, the default, takes ξ₂ = ξ₁.
    std::optional<double> ratio2{};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const RayleighTarget&) const = default;
};

/// Rayleigh damping C = a₀ M + a₁ K with given coefficients [bathe2014_FiniteElementProcedures].
///
/// The modal damping ratio of a mode of circular frequency ω is ξ(ω) = a₀ / (2ω) + a₁ ω / 2.
/// A Rayleigh object is a Damping callable: it copies K into C, scales it by a₁ and adds a₀ M.
/// M and K must be assembled. Their nonzero patterns may differ: K holds the entries of a tie
/// between two bodies, and M need not.
struct Rayleigh {
    /// Mass-proportional coefficient a₀ [1/T]; 0 by default.
    double alpha_M{0.0};
    /// Stiffness-proportional coefficient a₁ [T]; 0 by default.
    double beta_K{0.0};

    /// Coefficients that give the ratio ξ₁ at ω₁ and ξ₂ at ω₂.
    ///
    /// With one ratio ξ (ratio2 empty):
    ///
    ///     a₀ = 2 ξ ω₁ ω₂ / (ω₁ + ω₂),    a₁ = 2 ξ / (ω₁ + ω₂),
    ///
    /// and the ratio between ω₁ and ω₂ is below ξ. With two ratios, the solution of the 2×2
    /// system ξᵢ = a₀ / (2ωᵢ) + a₁ ωᵢ / 2, i = 1, 2:
    ///
    ///     a₀ = 2 ω₁ ω₂ (ξ₁ ω₂ − ξ₂ ω₁) / (ω₂² − ω₁²),
    ///     a₁ = 2 (ξ₂ ω₂ − ξ₁ ω₁) / (ω₂² − ω₁²)
    ///
    /// [bathe2014_FiniteElementProcedures].
    ///
    /// \param target  frequencies and ratios
    /// \return the coefficients
    /// \pre ω₁ + ω₂ > 0 with one ratio, ω₁ ≠ ω₂ with two (not checked)
    [[nodiscard]] static constexpr Rayleigh modal(const RayleighTarget& target) noexcept
    {
        const double omega1 = target.omega1;
        const double omega2 = target.omega2;
        if (!target.ratio2) {
            const double xi = target.ratio;
            return {.alpha_M = 2.0 * xi * omega1 * omega2 / (omega1 + omega2),
                    .beta_K = 2.0 * xi / (omega1 + omega2)};
        }
        // The 2×2 system
        //   [1/(2ω₁)  ω₁/2] [a₀]   [ξ₁]
        //   [1/(2ω₂)  ω₂/2] [a₁] = [ξ₂]
        const double xi1 = target.ratio;
        const double xi2 = *target.ratio2;
        return {.alpha_M = 2.0 * omega1 * omega2 * (xi1 * omega2 - xi2 * omega1) /
                           (omega2 * omega2 - omega1 * omega1),
                .beta_K =
                    2.0 * (xi2 * omega2 - xi1 * omega1) / (omega2 * omega2 - omega1 * omega1)};
    }

    /// Fills C = a₀ M + a₁ K.
    ///
    /// \param M  assembled mass matrix, read only
    /// \param K  assembled stiffness matrix, read only
    /// \param C  damping matrix, overwritten
    void operator()(Mat M, Mat K, Mat C) const
    {
        // C = a₁ K
        FALL_N_PETSC_CHECK(MatCopy(K, C, DIFFERENT_NONZERO_PATTERN));
        FALL_N_PETSC_CHECK(MatScale(C, beta_K));
        // C += a₀ M. PETSc compares the two patterns and adds value by value when they agree. With
        // SAME_NONZERO_PATTERN it would do so without the comparison, and give a wrong C when
        // K holds an entry that M does not hold.
        FALL_N_PETSC_CHECK(MatAXPY(C, alpha_M, M, UNKNOWN_NONZERO_PATTERN));
    }

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const Rayleigh&) const = default;
};

/// Mass-proportional damping C = a₀ M; the ratio ξ(ω) = a₀ / (2ω) falls with frequency.
///
/// \param alpha_M  mass-proportional coefficient a₀ [1/T]
/// \return the damping callable; it ignores K
inline Damping mass_proportional(double alpha_M)
{
    return [=](Mat M, Mat /*K*/, Mat C) {
        FALL_N_PETSC_CHECK(MatCopy(M, C, DIFFERENT_NONZERO_PATTERN));
        FALL_N_PETSC_CHECK(MatScale(C, alpha_M));
    };
}

/// Stiffness-proportional damping C = a₁ K; the ratio ξ(ω) = a₁ ω / 2 grows with frequency.
///
/// \param beta_K  stiffness-proportional coefficient a₁ [T]
/// \return the damping callable; it ignores M
inline Damping stiffness_proportional(double beta_K)
{
    return [=](Mat /*M*/, Mat K, Mat C) {
        FALL_N_PETSC_CHECK(MatCopy(K, C, DIFFERENT_NONZERO_PATTERN));
        FALL_N_PETSC_CHECK(MatScale(C, beta_K));
    };
}

/// No damping: an empty callable, which DynamicAnalysis reads as C = 0 and for which it
/// creates no damping matrix.
inline Damping none()
{
    return {};
}

} // namespace fall_n::solve
