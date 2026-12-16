#pragma once

/// \file
/// Viscous damping of DynamicAnalysis: solve::Damping, the callable that fills the damping
/// matrix C from the mass matrix M and a stiffness matrix K, and its factories rayleigh,
/// rayleigh_from_frequencies, rayleigh_from_single_ratio, mass_proportional,
/// stiffness_proportional and none. DynamicAnalysis passes its initial stiffness K_0, so
/// Rayleigh damping is C = a₀ M + a₁ K_0 [bathe2014_FiniteElementProcedures].

#include <cmath>
#include <functional>
#include <petsc.h>

namespace fall_n::solve {

/// Callable that fills the damping matrix: damping(M, K, C) writes C from M and K.
///
/// DynamicAnalysis calls it once in setup(), and again in refresh_mass_terms(), with its mass
/// matrix M, its initial stiffness K_0 as K and a zeroed matrix C made by DMCreateMatrix on the
/// DM of the model. C stays constant during the time integration. An empty callable means no
/// damping: the analysis then creates no C and the residual and Jacobian have no C terms. Any
/// callable with this signature may build C, for example a modal damping matrix.
///
/// Arguments: M the assembled mass matrix, K the assembled stiffness matrix and C the output
/// matrix, all with the layout of the DM of the model and owned by the caller.
using Damping = std::function<void(Mat M, Mat K, Mat C)>;



/// Rayleigh damping with given coefficients: C = a₀ M + a₁ K [bathe2014_FiniteElementProcedures].
///
/// The modal damping ratio of a mode of circular frequency ω is ξ(ω) = a₀ / (2ω) + a₁ ω / 2.
/// The callable copies K into C (DIFFERENT_NONZERO_PATTERN), scales it by a₁ and adds a₀ M
/// with MatAXPY and SAME_NONZERO_PATTERN.
///
/// \param alpha_M  mass-proportional coefficient a₀ [1/T]
/// \param beta_K   stiffness-proportional coefficient a₁ [T]
/// \return the damping callable; it captures the two coefficients by value
/// \pre M and K are assembled and have the same nonzero pattern, as matrices made by
///      DMCreateMatrix on one DM do (not checked)
inline Damping rayleigh(double alpha_M, double beta_K) {
    return [=](Mat M, Mat K, Mat C) {
        // C = a₁ K
        MatCopy(K, C, DIFFERENT_NONZERO_PATTERN);
        MatScale(C, beta_K);
        // C += a₀ M
        MatAXPY(C, alpha_M, M, SAME_NONZERO_PATTERN);
    };
}


/// Rayleigh damping that gives the ratio ξ₁ at ω₁ and ξ₂ at ω₂.
///
/// It solves the 2×2 system ξᵢ = a₀ / (2ωᵢ) + a₁ ωᵢ / 2, i = 1, 2:
///
///     a₀ = 2 ω₁ ω₂ (ξ₁ ω₂ − ξ₂ ω₁) / (ω₂² − ω₁²),
///     a₁ = 2 (ξ₂ ω₂ − ξ₁ ω₁) / (ω₂² − ω₁²),
///
/// and returns rayleigh(a₀, a₁) [bathe2014_FiniteElementProcedures].
///
/// \param omega1  first target circular frequency ω₁ [rad/T]
/// \param omega2  second target circular frequency ω₂ [rad/T]
/// \param xi1     damping ratio ξ₁ at ω₁, fraction of critical [-]
/// \param xi2     damping ratio ξ₂ at ω₂, fraction of critical [-]
/// \return the Rayleigh damping callable
/// \pre ω₁ ≠ ω₂ (not checked; equal frequencies divide by zero)
inline Damping rayleigh_from_frequencies(
    double omega1, double omega2,
    double xi1,    double xi2)
{
    // The 2×2 system
    //   [1/(2ω₁)  ω₁/2] [a₀]   [ξ₁]
    //   [1/(2ω₂)  ω₂/2] [a₁] = [ξ₂]
    double alpha = 2.0 * omega1 * omega2 * (xi1 * omega2 - xi2 * omega1) /
                   (omega2 * omega2 - omega1 * omega1);
    double beta  = 2.0 * (xi2 * omega2 - xi1 * omega1) /
                   (omega2 * omega2 - omega1 * omega1);

    return rayleigh(alpha, beta);
}


/// Rayleigh damping that gives the same ratio ξ at the two frequencies ω₁ and ω₂.
///
/// With ξ₁ = ξ₂ = ξ the system of rayleigh_from_frequencies reduces to
///
///     a₀ = 2 ξ ω₁ ω₂ / (ω₁ + ω₂),    a₁ = 2 ξ / (ω₁ + ω₂),
///
/// and the ratio between ω₁ and ω₂ is below ξ [bathe2014_FiniteElementProcedures].
///
/// \param omega1  first target circular frequency ω₁ [rad/T]
/// \param omega2  second target circular frequency ω₂ [rad/T]
/// \param xi      damping ratio ξ at both frequencies, fraction of critical [-]
/// \return the Rayleigh damping callable
/// \pre ω₁ + ω₂ > 0 (not checked)
inline Damping rayleigh_from_single_ratio(
    double omega1, double omega2, double xi)
{
    double alpha = 2.0 * xi * omega1 * omega2 / (omega1 + omega2);
    double beta  = 2.0 * xi / (omega1 + omega2);
    return rayleigh(alpha, beta);
}


/// Mass-proportional damping C = a₀ M; the ratio ξ(ω) = a₀ / (2ω) falls with frequency.
///
/// \param alpha_M  mass-proportional coefficient a₀ [1/T]
/// \return the damping callable; it ignores K
inline Damping mass_proportional(double alpha_M) {
    return [=](Mat M, Mat /*K*/, Mat C) {
        MatCopy(M, C, DIFFERENT_NONZERO_PATTERN);
        MatScale(C, alpha_M);
    };
}


/// Stiffness-proportional damping C = a₁ K; the ratio ξ(ω) = a₁ ω / 2 grows with frequency.
///
/// \param beta_K  stiffness-proportional coefficient a₁ [T]
/// \return the damping callable; it ignores M
inline Damping stiffness_proportional(double beta_K) {
    return [=](Mat /*M*/, Mat K, Mat C) {
        MatCopy(K, C, DIFFERENT_NONZERO_PATTERN);
        MatScale(C, beta_K);
    };
}


/// No damping: an empty callable, which DynamicAnalysis reads as C = 0 and for which it
/// creates no damping matrix.
inline Damping none() {
    return {};
}



}  // namespace fall_n::solve
