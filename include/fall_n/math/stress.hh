#pragma once

/// \file
/// Piola transformations between stress measures, the spatial tangent and stress invariants.
/// Converts between the Cauchy stress σ, the first and second Piola–Kirchhoff stresses P and
/// S and the Kirchhoff stress τ with the deformation gradient F, forms the Mandel stress M,
/// pushes the material tangent ℂ forward to the spatial tangent 𝕔, and evaluates the von Mises
/// stress, the mean stress and the triaxiality. C = FᵀF, b = FFᵀ and F = RU = VR are in
/// strain.hh.

#include <cstddef>
#include <cmath>

#include <Eigen/Dense>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>

namespace fall_n::math {

// ─────────────────────────────────────────────────────────────────────────────
//  Stress transformations (Piola transformations)
// ─────────────────────────────────────────────────────────────────────────────
//
//  With J = det F [BonetWood2008]
//    S → σ   σ = J⁻¹ F S Fᵀ    Piola push-forward        cauchy_stress(S, F)
//    σ → S   S = J F⁻¹ σ F⁻ᵀ   Piola pull-back           second_piola(σ, F)
//    S → P   P = F S           push-forward of one leg   first_piola(S, F)
//    P → S   S = F⁻¹ P         pull-back of one leg      second_piola(P, F)
//    S → τ   τ = F S Fᵀ = J σ  push-forward              kirchhoff_stress(S, F)

/// Cauchy stress σ from the second Piola–Kirchhoff stress S [BonetWood2008].
///
/// σ = J⁻¹ F S Fᵀ = J⁻¹ φ_*(S): the Piola push-forward of S to the current
/// configuration, with J = det F. Inverse of second_piola(σ, F).
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param S     second Piola–Kirchhoff stress [F/L²]
/// \param F     deformation gradient [-]
/// \return      σ [F/L²], the symmetric part of J⁻¹ F S Fᵀ
/// \pre         J = det F > 0 (assumed, not checked). J = 0 gives non-finite components.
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

/// Second Piola–Kirchhoff stress S from the Cauchy stress σ [BonetWood2008].
///
/// S = J F⁻¹ σ F⁻ᵀ = J φ^*(σ): the Piola pull-back of σ to the reference
/// configuration, with J = det F. Inverse of cauchy_stress(S, F).
///
/// \tparam dim    spatial dimension, 1 ≤ dim ≤ 3
/// \param sigma   Cauchy stress σ [F/L²]
/// \param F       deformation gradient [-]
/// \return        S [F/L²], the symmetric part of J F⁻¹ σ F⁻ᵀ
/// \pre           det F ≠ 0 (assumed, not checked)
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

/// First Piola–Kirchhoff stress P from the second Piola–Kirchhoff stress S [BonetWood2008].
///
/// P = F S: the push-forward of the first leg of S only, so P is a two-point tensor
/// and in general not symmetric. Equivalently P = J σ F⁻ᵀ.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param S     second Piola–Kirchhoff stress [F/L²]
/// \param F     deformation gradient [-]
/// \return      P [F/L²], a general Tensor2
template <std::size_t dim>
Tensor2<dim> first_piola(const SymmetricTensor2<dim>& S,
                                      const Tensor2<dim>& F) {
    return Tensor2<dim>{(F.matrix() * S.matrix()).eval()};
}

/// Second Piola–Kirchhoff stress S from the first Piola–Kirchhoff stress P [BonetWood2008].
///
/// S = F⁻¹ P: the pull-back of the spatial leg of P to the reference configuration.
/// The result keeps the symmetric part, which is exact when P comes from a
/// symmetric S. Inverse of first_piola(S, F).
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param P     first Piola–Kirchhoff stress [F/L²]
/// \param F     deformation gradient [-]
/// \return      S [F/L²], the symmetric part of F⁻¹ P
/// \pre         det F ≠ 0 (assumed, not checked)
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

/// Spatial tangent 𝕔 from the material tangent ℂ = ∂S/∂E [BonetWood2008].
///
/// 𝕔_ijkl = J⁻¹ F_iI F_jJ F_kK F_lL ℂ_IJKL, that is 𝕔 = J⁻¹ φ_*(ℂ): the Piola
/// push-forward of ℂ to the current configuration. 𝕔 is the tangent of the
/// Truesdell rate of σ, σ° = 𝕔 : d (Truesdell-type), not of the Jaumann rate.
///
/// Both tensors use the Voigt convention of Tensor4 (entry (I, J) = ℂ_ijkl). In Voigt form
/// the map is a congruence 𝕔 = J⁻¹ M ℂ Mᵀ with an N × N matrix M built from F. The function
/// instead sums over the four indices of each entry, which costs O(N² dim⁴) operations and
/// needs no engineering-shear factors. It works for any dim ∈ {1, 2, 3}.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param CC    material tangent ℂ = ∂S/∂E [F/L²]
/// \param F     deformation gradient [-]
/// \return      𝕔 [F/L²]
/// \pre         J = det F > 0 (assumed, not checked). J = 0 gives non-finite entries.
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

namespace fall_n::math {

// ─────────────────────────────────────────────────────────────────────────────
//  Kirchhoff stress
// ─────────────────────────────────────────────────────────────────────────────

/// Kirchhoff stress τ from the second Piola–Kirchhoff stress S [BonetWood2008].
///
/// τ = F S Fᵀ = φ_*(S) = J σ: the push-forward of S to the current configuration,
/// without the factor J⁻¹ of the Cauchy stress.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param S     second Piola–Kirchhoff stress [F/L²]
/// \param F     deformation gradient [-]
/// \return      τ [F/L²], the symmetric part of F S Fᵀ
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

/// Symmetric part of the Mandel stress M = C S.
///
/// The product of two symmetric tensors is in general not symmetric. The function returns
/// sym(CS) = ½(CS + SC) and discards the skew part. The result is the full M exactly when C
/// and S commute (coaxial tensors), as for an isotropic response. In that case M is
/// work-conjugate to the Hencky strain E_H = ½ ln C. For an anisotropic response the
/// discarded skew part is in general nonzero and the caller has to account for it.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param S     second Piola–Kirchhoff stress [F/L²]
/// \param C     right Cauchy–Green tensor C = FᵀF [-]
/// \return      sym(CS) [F/L²]
template <std::size_t dim>
SymmetricTensor2<dim> mandel_stress(const SymmetricTensor2<dim>& S,
                              const SymmetricTensor2<dim>& C) {
    // Tₘ = C·S  (matrix product of two symmetric tensors — generally non-sym)
    // For isotropic: they commute → Tₘ is symmetric
    const Eigen::Matrix<double, dim, dim> result = C.matrix() * S.matrix();
    return SymmetricTensor2<dim>{Tensor2<dim>{result}};
}

/// Von Mises equivalent stress σ_eq = √(3/2) ‖dev σ‖.
///
/// ‖·‖ is the Frobenius norm and dev σ = σ − (tr σ / dim) I. For dim = 3 this is the
/// usual equivalent stress. For dim < 3 it is the value of the dim × dim tensor, not of a
/// plane-stress or plane-strain three-dimensional state. The formula applies to any
/// symmetric stress measure passed in (σ, S or τ).
///
/// \tparam dim    spatial dimension, 1 ≤ dim ≤ 3
/// \param sigma   symmetric stress [F/L²]
/// \return        σ_eq [F/L²], non-negative
template <std::size_t dim>
double von_mises(const SymmetricTensor2<dim>& sigma) {
    auto sdev = sigma.deviatoric();
    return std::sqrt(1.5) * sdev.norm();
}

/// Mean (hydrostatic) stress p = tr σ / dim.
///
/// The trace is divided by dim, so p equals the three-dimensional mean stress tr σ / 3
/// only for dim = 3.
///
/// \tparam dim    spatial dimension, 1 ≤ dim ≤ 3
/// \param sigma   symmetric stress [F/L²]
/// \return        p [F/L²], positive in tension
template <std::size_t dim>
double mean_stress(const SymmetricTensor2<dim>& sigma) {
    return sigma.trace() / static_cast<double>(dim);
}

/// Stress triaxiality η = p / σ_eq, the ratio of mean_stress() to von_mises().
///
/// When σ_eq < 10⁻³⁰, in the units of σ, the function returns 0 instead of dividing.
///
/// \tparam dim    spatial dimension, 1 ≤ dim ≤ 3
/// \param sigma   symmetric stress [F/L²]
/// \return        η [-]
template <std::size_t dim>
double triaxiality(const SymmetricTensor2<dim>& sigma) {
    double seq = von_mises(sigma);
    if (seq < 1e-30) return 0.0;
    return mean_stress(sigma) / seq;
}

}  // namespace fall_n::math
