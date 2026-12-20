// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Kinematic tensors and strain measures computed from a deformation gradient F = ∂x/∂X.
/// Provides C = FᵀF, b = FFᵀ, the polar decomposition F = RU = VR, the Lagrangian strains
/// (Green–Lagrange, Hencky, Biot, Seth–Hill), the Eulerian strains (Almansi, Eulerian Hencky),
/// the small-strain tensor and rotation, and the rate measures L, d and w. Strains are
/// SymmetricTensor2 values with tensor shear (no factor 2). J = det F is F.determinant().

#include <cstddef>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>

namespace fall_n::math {

// ─────────────────────────────────────────────────────────────────────────────
//  Kinematic products
// ─────────────────────────────────────────────────────────────────────────────

/// Right Cauchy–Green tensor C = FᵀF, the Lagrangian deformation tensor [BonetWood2008].
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient [-]
/// \return      C [-], symmetric, and positive definite when det F ≠ 0
template <std::size_t dim>
SymmetricTensor2<dim> right_cauchy_green(const Tensor2<dim>& F)
{
    auto FtF = (F.matrix().transpose() * F.matrix()).eval();
    return SymmetricTensor2<dim>{Tensor2<dim>{FtF}};
}

/// Left Cauchy–Green tensor b = FFᵀ, the Eulerian (Finger) deformation tensor [BonetWood2008].
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient [-]
/// \return      b [-], symmetric, and positive definite when det F ≠ 0
template <std::size_t dim>
SymmetricTensor2<dim> left_cauchy_green(const Tensor2<dim>& F)
{
    auto FFt = (F.matrix() * F.matrix().transpose()).eval();
    return SymmetricTensor2<dim>{Tensor2<dim>{FFt}};
}

// ─────────────────────────────────────────────────────────────────────────────
//  Polar decomposition
// ─────────────────────────────────────────────────────────────────────────────

/// Polar decomposition F = RU = VR into a rotation and two stretch tensors [BonetWood2008].
///
/// R is orthogonal, U = C^{1/2} is the right stretch tensor (reference configuration) and
/// V = R U Rᵀ is the left stretch tensor (current configuration). The algorithm is the
/// spectral decomposition C = FᵀF = Σᵢ λᵢ² Nᵢ ⊗ Nᵢ, then U = Σᵢ λᵢ Nᵢ ⊗ Nᵢ,
/// U⁻¹ = Σᵢ λᵢ⁻¹ Nᵢ ⊗ Nᵢ, R = F U⁻¹ and V = F Rᵀ. U and V keep the symmetric part of the
/// computed matrices.
///
/// \tparam dim  spatial dimension, 2 or 3
/// \param F     deformation gradient [-]
/// \return      an aggregate with members R (Tensor2<dim>), U and V (SymmetricTensor2<dim>),
///              in that order, so `auto [R, U, V] = polar_decompose(F)` binds them
/// \pre         det F > 0 (assumed, not checked). With det F < 0 the computed R has
///              det R = −1, and a singular F gives non-finite U⁻¹ and R.
/// \post        R ∈ SO(dim) up to round-off when det F > 0, and U, V are positive definite
template <std::size_t dim>
    requires(dim == 2 || dim == 3)
auto polar_decompose(const Tensor2<dim>& F)
{
    using SquareMatrix = Eigen::Matrix<double, dim, dim>;
    using ColumnVector = Eigen::Matrix<double, dim, 1>;

    // C = FᵀF, symmetric positive definite.
    SquareMatrix C_mat = F.matrix().transpose() * F.matrix();

    // Spectral decomposition of C.
    Eigen::SelfAdjointEigenSolver<SquareMatrix> solver(C_mat);
    auto evals = solver.eigenvalues();  // λᵢ² in ascending order
    auto evecs = solver.eigenvectors(); // columns = Nᵢ

    // U = C^{1/2} = Σ sqrt(λᵢ²) Nᵢ⊗Nᵢ ;  U⁻¹ = Σ (1/λᵢ) Nᵢ⊗Nᵢ
    SquareMatrix U_mat = SquareMatrix::Zero();
    SquareMatrix U_inv = SquareMatrix::Zero();
    for (std::size_t i = 0; i < dim; ++i) {
        double lam = std::sqrt(evals[i]);
        ColumnVector ni = evecs.col(i);
        U_mat += lam * ni * ni.transpose();
        U_inv += (1.0 / lam) * ni * ni.transpose();
    }

    SquareMatrix R_mat = F.matrix() * U_inv;             // R = F · U⁻¹
    SquareMatrix V_mat = F.matrix() * R_mat.transpose(); // V = F · Rᵀ = R · U · Rᵀ

    struct Result {
        Tensor2<dim> R;          ///< rotation R = F U⁻¹ [-]
        SymmetricTensor2<dim> U; ///< right stretch tensor U = C^{1/2} [-]
        SymmetricTensor2<dim> V; ///< left stretch tensor V = R U Rᵀ [-]
    };

    return Result{Tensor2<dim>{R_mat}, SymmetricTensor2<dim>{Tensor2<dim>{U_mat}},
                  SymmetricTensor2<dim>{Tensor2<dim>{V_mat}}};
}

// ─────────────────────────────────────────────────────────────────────────────
//  Lagrangian strain measures (reference configuration)
// ─────────────────────────────────────────────────────────────────────────────

/// Green–Lagrange strain E = ½(C − I) = ½(FᵀF − I) [BonetWood2008].
///
/// With F = I + ∇₀u, where ∇₀u is the displacement gradient with respect to X,
/// E = ½(∇₀u + ∇₀uᵀ + ∇₀uᵀ∇₀u). Its linear part is the small-strain tensor of
/// infinitesimal(). E is work-conjugate to the second Piola–Kirchhoff stress S and is the
/// strain of total Lagrangian formulations.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient [-]
/// \return      E [-], tensor shear (no factor 2)
template <std::size_t dim>
SymmetricTensor2<dim> green_lagrange(const Tensor2<dim>& F)
{
    auto C = right_cauchy_green(F);
    auto I = SymmetricTensor2<dim>::identity();
    return (C - I) * 0.5;
}

/// Hencky (logarithmic) strain E_H = ½ ln C = ln U [Holzapfel2000].
///
/// ln C is evaluated through the eigensystem of C. For an isotropic response, where C and S
/// commute, E_H is work-conjugate to the Mandel stress M = CS (see mandel_stress()).
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient [-]
/// \return      E_H [-], tensor shear (no factor 2)
/// \pre         det F ≠ 0, so that C is positive definite (assumed, not checked)
template <std::size_t dim>
SymmetricTensor2<dim> hencky(const Tensor2<dim>& F)
{
    auto C = right_cauchy_green(F);
    return C.log() * 0.5;
}

/// Biot strain E_B = U − I, with the right stretch tensor U = C^{1/2} [Holzapfel2000].
///
/// Its work conjugate is the Biot stress, the symmetric part of RᵀP.
///
/// \tparam dim  spatial dimension, 2 or 3
/// \param F     deformation gradient [-]
/// \return      E_B [-], tensor shear (no factor 2)
/// \pre         det F ≠ 0 (assumed, not checked)
template <std::size_t dim>
    requires(dim >= 2)
SymmetricTensor2<dim> biot(const Tensor2<dim>& F)
{
    auto C = right_cauchy_green(F);
    auto U = C.sqrt();
    auto I = SymmetricTensor2<dim>::identity();
    return U - I;
}

/// Seth–Hill strain E⁽ᵐ⁾ = (1/2m)(U²ᵐ − I) = (1/2m)(Cᵐ − I), a family of strains [Holzapfel2000].
///
/// The parameter m recovers the following measures:
///  - m = 1 gives the Green–Lagrange strain ½(C − I),
///  - m = ½ gives the Biot strain U − I,
///  - m → 0 gives the Hencky strain ½ ln C,
///  - m = −½ gives I − U⁻¹,
///  - m = −1 gives ½(I − C⁻¹) = Rᵀ e R, with e the Almansi strain.
///
/// For |m| < 10⁻¹⁰ the function returns hencky(F), the limit m → 0, instead of dividing by
/// a vanishing 2m. Otherwise Cᵐ is evaluated through the eigensystem of C.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient [-]
/// \param m     family parameter [-]
/// \return      E⁽ᵐ⁾ [-], tensor shear (no factor 2)
/// \pre         det F ≠ 0, so that C is positive definite (assumed, not checked)
template <std::size_t dim>
SymmetricTensor2<dim> seth_hill(const Tensor2<dim>& F, double m)
{
    constexpr double eps = 1e-10;

    if (std::abs(m) < eps) {
        // Limit: m → 0  ⇒  E^(0) = ½ ln(C)
        return hencky(F);
    }

    auto C = right_cauchy_green(F);
    auto I = SymmetricTensor2<dim>::identity();

    // U^{2m} = C^m  (since U² = C, so U^{2m} = (U²)^m = C^m)
    auto C_m = C.pow(m);

    return (C_m - I) * (1.0 / (2.0 * m));
}

// ─────────────────────────────────────────────────────────────────────────────
//  Eulerian strain measures (current configuration)
// ─────────────────────────────────────────────────────────────────────────────

/// Almansi (Euler–Almansi) strain e = ½(I − b⁻¹) = ½(I − F⁻ᵀF⁻¹) [BonetWood2008].
///
/// It is the push-forward e = F⁻ᵀ E F⁻¹ of the Green–Lagrange strain E to the current
/// configuration. b⁻¹ is the closed-form inverse of SymmetricTensor2.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient [-]
/// \return      e [-], tensor shear (no factor 2)
/// \pre         det F ≠ 0 (assumed, not checked)
template <std::size_t dim>
SymmetricTensor2<dim> almansi(const Tensor2<dim>& F)
{
    auto b = left_cauchy_green(F);
    auto I = SymmetricTensor2<dim>::identity();
    return (I - b.inverse()) * 0.5;
}

/// Eulerian Hencky strain e_H = ½ ln b = ln V.
///
/// It is the rotation of the Lagrangian Hencky strain, e_H = R E_H Rᵀ, with R from the polar
/// decomposition. ln b is evaluated through the eigensystem of b.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient [-]
/// \return      e_H [-], tensor shear (no factor 2)
/// \pre         det F ≠ 0, so that b is positive definite (assumed, not checked)
template <std::size_t dim>
SymmetricTensor2<dim> eulerian_hencky(const Tensor2<dim>& F)
{
    auto b = left_cauchy_green(F);
    return b.log() * 0.5;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Small-strain limit
// ─────────────────────────────────────────────────────────────────────────────

/// Small-strain tensor ε = sym(∇u) = ½(∇u + ∇uᵀ), with ∇u = F − I [BonetWood2008].
///
/// It is the linearization of the strain measures of this file about F = I. All of them
/// agree with it to first order in ∇u. The result holds tensor shear ε_ij. The engineering
/// shear γ_ij = 2ε_ij is in voigt_engineering().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient F = I + ∇u [-]
/// \return      ε [-], tensor shear (no factor 2)
template <std::size_t dim>
SymmetricTensor2<dim> infinitesimal(const Tensor2<dim>& F)
{
    auto I = Tensor2<dim>::identity();
    auto grad_u = F - I; // ∇u = F - I
    return SymmetricTensor2<dim>{grad_u.symmetric_part()};
}

/// Small-rotation tensor ω = skw(∇u) = ½(∇u − ∇uᵀ), with ∇u = F − I.
///
/// The skew counterpart of infinitesimal(), so that ∇u = ε + ω.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F     deformation gradient F = I + ∇u [-]
/// \return      ω [-], skew-symmetric
template <std::size_t dim>
Tensor2<dim> infinitesimal_rotation(const Tensor2<dim>& F)
{
    auto I = Tensor2<dim>::identity();
    auto grad_u = F - I;
    return grad_u.skew_part();
}

// ─────────────────────────────────────────────────────────────────────────────
//  Velocity gradient measures (rate form)
// ─────────────────────────────────────────────────────────────────────────────

/// Spatial velocity gradient L = ∂v/∂x = Ḟ F⁻¹ [BonetWood2008].
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param F_dot material time derivative Ḟ of the deformation gradient [1/T]
/// \param F     deformation gradient [-]
/// \return      L [1/T]
/// \pre         det F ≠ 0 (assumed, not checked)
template <std::size_t dim>
Tensor2<dim> velocity_gradient(const Tensor2<dim>& F_dot, const Tensor2<dim>& F)
{
    return Tensor2<dim>{(F_dot.matrix() * F.matrix().inverse()).eval()};
}

/// Rate of deformation d = sym L = ½(L + Lᵀ) [BonetWood2008].
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param L     spatial velocity gradient [1/T]
/// \return      d [1/T], tensor shear (no factor 2)
template <std::size_t dim>
SymmetricTensor2<dim> rate_of_deformation(const Tensor2<dim>& L)
{
    return SymmetricTensor2<dim>{L.symmetric_part()};
}

/// Spin tensor w = skw L = ½(L − Lᵀ) [BonetWood2008].
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param L     spatial velocity gradient [1/T]
/// \return      w [1/T], skew-symmetric
template <std::size_t dim>
Tensor2<dim> spin_tensor(const Tensor2<dim>& L)
{
    return L.skew_part();
}

} // namespace fall_n::math
