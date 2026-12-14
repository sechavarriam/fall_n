#ifndef FALL_N_TENSOR_OPERATIONS_HH
#define FALL_N_TENSOR_OPERATIONS_HH

// =============================================================================
//  TensorOperations.hh — Continuum mechanics tensor operations
// =============================================================================
//
//  The Piola transformations between the stress measures (S ↔ σ ↔ P) and the
//  push-forward of the material tangent (ℂ → 𝕔). The kinematic products C = FᵀF,
//  b = FFᵀ and the polar decomposition F = R U = V R are in StrainMeasures.hh.
//
//  All functions are in namespace fall_n::math.
//
// =============================================================================

#include <cstddef>

#include <Eigen/Dense>

#include "Tensor2.hh"
#include "SymmetricTensor2.hh"
#include "Tensor4.hh"

namespace fall_n::math {

// ─────────────────────────────────────────────────────────────────────────────
//  Stress transformations (Piola transformations)
// ─────────────────────────────────────────────────────────────────────────────
//
//  Given F with J = det(F):
//
//    Cauchy → 2nd Piola-Kirchhoff:  S = J F⁻¹ · σ · F⁻ᵀ   (pull-back)
//    2nd PK → Cauchy:               σ = (1/J) F · S · Fᵀ   (push-forward)
//
//    Cauchy → Kirchhoff:            τ = J σ
//    Kirchhoff → Cauchy:            σ = τ / J
//
//    2nd PK → 1st PK:              P = F · S    (two-point tensor)
//    1st PK → 2nd PK:              S = F⁻¹ · P
//
//    Cauchy → 1st PK:              P = J σ · F⁻ᵀ

/// Cauchy stress from the second Piola–Kirchhoff stress S.
///
/// σ = J⁻¹ F S Fᵀ = J⁻¹ φ_*(S): the Piola push-forward of S to the current
/// configuration, with J = det F.
template <std::size_t dim>
SymmetricTensor2<dim> cauchy_stress(const SymmetricTensor2<dim>& S,
                                    const Tensor2<dim>& F) {
    const double J = F.determinant();
    // Evaluate into a concrete matrix within this statement: F.matrix() and
    // S.matrix() return temporaries by value, and an `auto` Eigen product
    // would hold dangling references to them once the statement ends.
    const Eigen::Matrix<double, dim, dim> result =
        (1.0 / J) * F.matrix() * S.matrix() * F.matrix().transpose();
    return SymmetricTensor2<dim>{Tensor2<dim>{result}};
}

/// Second Piola–Kirchhoff stress from the Cauchy stress σ.
///
/// S = J F⁻¹ σ F⁻ᵀ = J φ^*(σ): the Piola pull-back of σ to the reference
/// configuration, with J = det F. Inverse of cauchy_stress(S, F).
template <std::size_t dim>
SymmetricTensor2<dim> second_piola(const SymmetricTensor2<dim>& sigma,
                                 const Tensor2<dim>& F) {
    const double J = F.determinant();
    // Evaluate F⁻¹ into a concrete matrix: F.matrix() is a temporary, so an
    // `auto` inverse expression would dangle past this statement.
    const Eigen::Matrix<double, dim, dim> F_inv = F.matrix().inverse();
    const Eigen::Matrix<double, dim, dim> result =
        J * F_inv * sigma.matrix() * F_inv.transpose();
    return SymmetricTensor2<dim>{Tensor2<dim>{result}};
}

/// First Piola–Kirchhoff stress from the second Piola–Kirchhoff stress S.
///
/// P = F S: the push-forward of the first leg of S only, so P is a two-point tensor
/// and in general not symmetric.
template <std::size_t dim>
Tensor2<dim> first_piola(const SymmetricTensor2<dim>& S,
                                      const Tensor2<dim>& F) {
    return Tensor2<dim>{(F.matrix() * S.matrix()).eval()};
}

/// Second Piola–Kirchhoff stress from the first Piola–Kirchhoff stress P.
///
/// S = F⁻¹ P: the pull-back of the spatial leg of P to the reference configuration.
/// The result keeps the symmetric part, which is exact when P comes from a
/// symmetric S. Inverse of first_piola(S, F).
template <std::size_t dim>
SymmetricTensor2<dim> second_piola(const Tensor2<dim>& P,
                                               const Tensor2<dim>& F) {
    const Eigen::Matrix<double, dim, dim> result =
        F.matrix().inverse() * P.matrix();
    return SymmetricTensor2<dim>{Tensor2<dim>{result}};
}

// ─────────────────────────────────────────────────────────────────────────────
//  Tangent tensor transformations
// ─────────────────────────────────────────────────────────────────────────────
//
//  Push-forward of the material tangent ℂ (4th order):
//    𝕔_ijkl = (1/J) F_iI F_jJ F_kK F_lL ℂ_IJKL
//
//  ℂ = ∂S/∂E is the material tangent. 𝕔 = J⁻¹ φ_*(ℂ) is the spatial tangent that
//  relates the Truesdell rate of the Cauchy stress to the rate of deformation d,
//  σ° = 𝕔 : d [Bonet and Wood 2008]. It is not a Jaumann-rate tangent.
//
//  In Voigt notation this is a congruence transformation 𝕔 = J⁻¹ M ℂ Mᵀ, with M
//  the 6×6 matrix built from F. The function below contracts the four indices
//  directly, which is slower and independent of the engineering-strain factors.

/// Spatial tangent from the material tangent ℂ = ∂S/∂E.
///
/// 𝕔_ijkl = J⁻¹ F_iI F_jJ F_kK F_lL ℂ_IJKL, that is 𝕔 = J⁻¹ φ_*(ℂ): the Piola
/// push-forward of ℂ to the current configuration. 𝕔 is the tangent of the
/// Truesdell rate of σ (Truesdell-type), not of the Jaumann rate.
///
/// Works for any dim ∈ {1, 2, 3}.
template <std::size_t dim>
Tensor4<dim> spatial_tangent(const Tensor4<dim>& CC,
                                   const Tensor2<dim>& F) {
    const double J = F.determinant();
    const auto& Fm = F.matrix();

    constexpr auto N = Tensor4<dim>::num_components;
    using ST2 = SymmetricTensor2<dim>;

    Eigen::Matrix<double, N, N> c_voigt = Eigen::Matrix<double, N, N>::Zero();

    for (std::size_t A = 0; A < N; ++A) {
        auto [i, j] = ST2::tensor_indices(A);
        for (std::size_t B = 0; B < N; ++B) {
            auto [k, l] = ST2::tensor_indices(B);

            double sum = 0.0;
            for (std::size_t I = 0; I < dim; ++I)
            for (std::size_t J = 0; J < dim; ++J) {
                std::size_t IJ = ST2::voigt_index(I, J);
                for (std::size_t K = 0; K < dim; ++K)
                for (std::size_t L = 0; L < dim; ++L) {
                    std::size_t KL = ST2::voigt_index(K, L);
                    sum += Fm(i,I) * Fm(j,J) * CC(IJ, KL) * Fm(k,K) * Fm(l,L);
                }
            }
            c_voigt(A, B) = sum / J;
        }
    }

    return Tensor4<dim>{c_voigt};
}

}  // namespace fall_n::math

#endif // FALL_N_TENSOR_OPERATIONS_HH
