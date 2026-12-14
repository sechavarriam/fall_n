#ifndef FALL_N_STRESS_MEASURES_HH
#define FALL_N_STRESS_MEASURES_HH

// =============================================================================
//  StressMeasures.hh — Stress tensors and their transformations
// =============================================================================
//
//  Stress measures in continuum mechanics, and the Piola transformations
//  that relate them.  All transformations depend on F (deformation gradient):
//
//  ─── Reference-configuration stresses ───
//    S   2nd Piola-Kirchhoff  (symmetric, work-conjugate to E_GL)
//    P   1st Piola-Kirchhoff  (non-symmetric, two-point tensor, P = F·S)
//    Tₘ  Mandel stress        (Tₘ = C·S, work-conjugate to Hencky E_H)
//
//  ─── Current-configuration stresses ───
//    σ   Cauchy (true)        (symmetric, σ = (1/J) F·S·Fᵀ)
//    τ   Kirchhoff            (τ = J·σ = F·S·Fᵀ, symmetric)
//
//  ─── Piola transformations (TensorOperations.hh) ───
//    cauchy_stress:  S → σ     σ = J⁻¹ F·S·Fᵀ = J⁻¹ φ_*(S)   (push-forward)
//    second_piola:   σ → S     S = J F⁻¹·σ·F⁻ᵀ = J φ^*(σ)    (pull-back)
//    first_piola:    S → P     P = F·S                       (push-forward of one leg)
//    second_piola:   P → S     S = F⁻¹·P                     (pull-back of one leg)
//
//  This file: Kirchhoff from S (τ = F·S·Fᵀ = J σ), Mandel (Tₘ = C·S = Fᵀ·τ·F⁻ᵀ),
//  von Mises, hydrostatic and triaxiality. All functions are in namespace fall_n::math.
//
// =============================================================================

#include <cstddef>

#include "Tensor2.hh"
#include "SymmetricTensor2.hh"
#include "TensorOperations.hh"

namespace fall_n::math {

// ─────────────────────────────────────────────────────────────────────────────
//  Kirchhoff stress
// ─────────────────────────────────────────────────────────────────────────────

/// Kirchhoff stress from the second Piola–Kirchhoff stress S.
///
/// τ = F S Fᵀ = φ_*(S) = J σ: the push-forward of S to the current configuration,
/// without the factor J⁻¹ of the Cauchy stress.
template <std::size_t dim>
SymmetricTensor2<dim> kirchhoff_stress(const SymmetricTensor2<dim>& S,
                                          const Tensor2<dim>& F) {
    const Eigen::Matrix<double, dim, dim> result =
        F.matrix() * S.matrix() * F.matrix().transpose();
    return SymmetricTensor2<dim>{Tensor2<dim>{result}};
}

// ─────────────────────────────────────────────────────────────────────────────
//  Mandel stress
// ─────────────────────────────────────────────────────────────────────────────

/// Mandel stress:  Tₘ = C · S
///
/// Work-conjugate to the logarithmic (Hencky) strain rate Ḋ = dE_H/dt.
/// The Mandel stress is symmetric for isotropic materials and naturally
/// connects logarithmic stress-strain measures.
///
/// Returns a SymmetricTensor2 (true only for isotropic materials).
/// For anisotropic materials the Mandel stress is generally non-symmetric,
/// and one would need to return Tensor2 instead. The caller must be aware.
template <std::size_t dim>
SymmetricTensor2<dim> mandel_stress(const SymmetricTensor2<dim>& S,
                              const SymmetricTensor2<dim>& C) {
    // Tₘ = C·S  (matrix product of two symmetric tensors — generally non-sym)
    // For isotropic: they commute → Tₘ is symmetric
    const Eigen::Matrix<double, dim, dim> result = C.matrix() * S.matrix();
    return SymmetricTensor2<dim>{Tensor2<dim>{result}};
}

/// Von Mises equivalent stress:  σ_eq = √(3/2) ‖dev(σ)‖
///
/// This is independent of the stress type — works for σ, S, or τ.
template <std::size_t dim>
double von_mises(const SymmetricTensor2<dim>& sigma) {
    auto sdev = sigma.deviatoric();
    return std::sqrt(1.5) * sdev.norm();
}

/// Mean (hydrostatic) stress:  p = (1/3) tr(σ)
template <std::size_t dim>
double mean_stress(const SymmetricTensor2<dim>& sigma) {
    return sigma.trace() / static_cast<double>(dim);
}

/// Stress triaxiality:  η = p / σ_eq
template <std::size_t dim>
double triaxiality(const SymmetricTensor2<dim>& sigma) {
    double seq = von_mises(sigma);
    if (seq < 1e-30) return 0.0;
    return mean_stress(sigma) / seq;
}

}  // namespace fall_n::math

#endif // FALL_N_STRESS_MEASURES_HH
