// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Fourth-order tensors of ℝ^dim with minor symmetries, stored as Voigt matrices.
/// Declares the class template Tensor4, an N × N matrix with N = voigt_size<dim>() whose entry
/// (I, J) is the component ℂ_ijkl of the Voigt index pairs I = (i, j) and J = (k, l), with
/// builders for isotropic elasticity and for the symmetric identity and the volumetric and
/// deviatoric projectors, and the free functions contract and outer_product. Typical values
/// are the material tangent ℂ = ∂S/∂E and the spatial tangent 𝕔.

#include <cstddef>
#include <cmath>

#include <Eigen/Dense>

#include <fall_n/math/SymmetricTensor2.hh>

namespace fall_n::math {

/// Fourth-order tensor ℂ with minor symmetries ℂ_ijkl = ℂ_jikl = ℂ_ijlk, as an N × N matrix.
///
/// Entry (I, J) of the matrix is the tensor component ℂ_ijkl, where (i, j) and (k, l) are the
/// tensor indices of the Voigt indices I and J (SymmetricTensor2::tensor_indices), with no
/// factor on shear rows or columns. With this storage the double contraction ℂ : ε of a
/// symmetric ε is matrix() · ε.voigt_engineering(), the product with the engineering-shear
/// vector, and the result holds tensor components. The isotropic builders below and the
/// hyperelastic material tangents of the library follow this convention.
///
/// Major symmetry ℂ_ijkl = ℂ_klij, equivalent to a symmetric matrix, is not enforced. It holds
/// for hyperelastic tangents and has_major_symmetry() tests it.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
template <std::size_t dim>
    requires Embeddable<dim>
class Tensor4 {
public:
    // ── Types and constants ──────────────────────────────────────────────────

    static constexpr std::size_t dimension = dim; ///< spatial dimension dim
    /// Voigt size N = voigt_size<dim>(), the number of rows and of columns of the matrix.
    static constexpr std::size_t num_components = voigt_size<dim>();

    /// Eigen N × N matrix type of the Voigt storage.
    using matrix_type = Eigen::Matrix<double, num_components, num_components>;
    /// Eigen column vector with N entries, the Voigt vector type of SymmetricTensor2<dim>.
    using voigt_type = Eigen::Matrix<double, num_components, 1>;

    // ── Construction ─────────────────────────────────────────────────────────

    /// Zero tensor.
    constexpr Tensor4() noexcept : data_{matrix_type::Zero()} {}

    /// Tensor whose Voigt matrix is m, with entry (I, J) read as the component ℂ_ijkl.
    ///
    /// \tparam Derived  Eigen expression type assignable to matrix_type
    /// \param m         N × N Voigt matrix in the convention of this class
    template <typename Derived>
    constexpr explicit Tensor4(const Eigen::MatrixBase<Derived>& m) noexcept : data_{m}
    {
    }

    /// Zero tensor.
    static constexpr Tensor4 zero() noexcept { return Tensor4{}; }

    // ── Isotropic elasticity tensor builders ──────────────────────────────────

    /// Isotropic linear elasticity tensor from the Lamé parameters λ and μ [BonetWood2008].
    ///
    /// ℂ = λ I ⊗ I + 2μ 𝕀ˢʸᵐ, that is ℂ_ijkl = λ δ_ij δ_kl + μ(δ_ik δ_jl + δ_il δ_jk). The
    /// normal block holds λ + 2μ on the diagonal and λ off it, and each shear diagonal entry
    /// holds μ = ℂ₁₂₁₂. With engineering shear strain this gives σ₁₂ = μ γ₁₂ = 2μ ε₁₂.
    /// For dim = 3 the matrix is
    ///
    ///     | λ+2μ  λ     λ     0  0  0 |
    ///     | λ     λ+2μ  λ     0  0  0 |
    ///     | λ     λ     λ+2μ  0  0  0 |
    ///     | 0     0     0     μ  0  0 |
    ///     | 0     0     0     0  μ  0 |
    ///     | 0     0     0     0  0  μ |
    ///
    /// For dim = 2 it is the 3 × 3 plane-strain matrix (a 2 × 2 normal block and one shear
    /// entry μ), and for dim = 1 it is the single entry λ + 2μ.
    ///
    /// \param lambda  first Lamé parameter λ [F/L²]
    /// \param mu      shear modulus μ [F/L²]
    /// \return        ℂ in the Voigt convention of this class
    static constexpr Tensor4 isotropic_lame(double lambda, double mu) noexcept
    {
        Tensor4 C;
        // Diagonal (normal components)
        for (std::size_t i = 0; i < dim; ++i)
            C.data_(i, i) = lambda + 2.0 * mu;

        // Off-diagonal (normal-normal coupling)
        for (std::size_t i = 0; i < dim; ++i)
            for (std::size_t j = i + 1; j < dim; ++j) {
                C.data_(i, j) = lambda;
                C.data_(j, i) = lambda;
            }

        // Shear block
        for (std::size_t k = dim; k < num_components; ++k)
            C.data_(k, k) = mu;

        return C;
    }

    /// Isotropic linear elasticity tensor from Young's modulus E and Poisson's ratio ν.
    ///
    /// Converts to the Lamé parameters λ = Eν / ((1 + ν)(1 − 2ν)) and μ = E / (2(1 + ν))
    /// [BonetWood2008] and returns isotropic_lame(λ, μ).
    ///
    /// \param E   Young's modulus [F/L²]
    /// \param nu  Poisson's ratio ν [-]
    /// \return    ℂ in the Voigt convention of this class
    /// \pre       −1 < ν < ½ (assumed, not checked). ν = ½ divides by zero.
    static constexpr Tensor4 isotropic(double E, double nu) noexcept
    {
        double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        double mu = E / (2.0 * (1.0 + nu));
        return isotropic_lame(lambda, mu);
    }

    // ── Fourth-order identity tensors ────────────────────────────────────────

    /// Symmetric fourth-order identity 𝕀ˢʸᵐ_ijkl = ½(δ_ik δ_jl + δ_il δ_jk), so 𝕀ˢʸᵐ : T = sym T.
    ///
    /// Its Voigt matrix is diag(1, …, 1, ½, …, ½), with 1 on the dim normal rows and
    /// ½ = 𝕀ˢʸᵐ₁₂₁₂ on the shear rows. matrix() · T.voigt_engineering() returns T.voigt() for a
    /// symmetric T.
    static constexpr Tensor4 symmetric_identity() noexcept
    {
        Tensor4 I;
        for (std::size_t i = 0; i < dim; ++i)
            I.data_(i, i) = 1.0;
        for (std::size_t k = dim; k < num_components; ++k)
            I.data_(k, k) = 0.5;
        return I;
    }

    /// Volumetric projector 𝕀ᵛᵒˡ_ijkl = (1/dim) δ_ij δ_kl, so 𝕀ᵛᵒˡ : T = (tr T / dim) I.
    ///
    /// Every entry of the dim × dim normal block holds 1/dim and the other entries are zero.
    static constexpr Tensor4 volumetric_projector() noexcept
    {
        Tensor4 P;
        const double val = 1.0 / static_cast<double>(dim);
        for (std::size_t i = 0; i < dim; ++i)
            for (std::size_t j = 0; j < dim; ++j)
                P.data_(i, j) = val;
        return P;
    }

    /// Deviatoric projector 𝕀ᵈᵉᵛ = 𝕀ˢʸᵐ − 𝕀ᵛᵒˡ, so 𝕀ᵈᵉᵛ : T = dev T = T − (tr T / dim) I.
    static constexpr Tensor4 deviatoric_projector() noexcept
    {
        auto I_sym = symmetric_identity();
        auto I_vol = volumetric_projector();
        Tensor4 P;
        P.data_ = I_sym.data_ - I_vol.data_;
        return P;
    }

    // ── Element access ───────────────────────────────────────────────────────

    /// Voigt matrix entry (I, J), the component ℂ_ijkl. Checked only by Eigen debug assertions.
    constexpr double operator()(std::size_t I, std::size_t J) const noexcept { return data_(I, J); }
    /// Writable reference to the Voigt matrix entry (I, J).
    constexpr double& operator()(std::size_t I, std::size_t J) noexcept { return data_(I, J); }

    /// Voigt matrix of the tensor, N × N, with entry (I, J) = ℂ_ijkl (read-only).
    constexpr const matrix_type& matrix() const noexcept { return data_; }
    /// Voigt matrix of the tensor, writable. Writes change the tensor.
    constexpr matrix_type& matrix() noexcept { return data_; }

    // ── Contraction with SymmetricTensor2 ────────────────────────────────────

    /// Double contraction σ = ℂ : ε, that is σ_ij = Σ_kl ℂ_ijkl ε_kl.
    ///
    /// The Voigt matrix stores ℂ_ijkl once per Voigt pair (entry (I, J) = ℂ_ijkl, the
    /// convention of the builders above), so a shear pair (k, l) and its transpose (l, k)
    /// both enter through the engineering shear 2 ε_kl:
    ///
    ///     σ_Voigt = matrix() · ε.voigt_engineering()
    ///
    /// The result holds tensor components.
    ///
    /// \param e  symmetric tensor ε, with tensor (not engineering) shear components
    /// \return   σ = ℂ : ε
    constexpr SymmetricTensor2<dim> contract(const SymmetricTensor2<dim>& e) const noexcept
    {
        return SymmetricTensor2<dim>{(data_ * e.voigt_engineering()).eval()};
    }

    // ── Algebraic operations ─────────────────────────────────────────────────

    /// Entry-wise sum.
    constexpr Tensor4 operator+(const Tensor4& other) const noexcept
    {
        return Tensor4{(data_ + other.data_).eval()};
    }

    /// Entry-wise difference.
    constexpr Tensor4 operator-(const Tensor4& other) const noexcept
    {
        return Tensor4{(data_ - other.data_).eval()};
    }

    /// Product with a scalar.
    constexpr Tensor4 operator*(double scalar) const noexcept
    {
        return Tensor4{(data_ * scalar).eval()};
    }

    /// Division by a scalar. A zero scalar is not checked and gives non-finite entries.
    constexpr Tensor4 operator/(double scalar) const noexcept
    {
        return Tensor4{(data_ / scalar).eval()};
    }

    /// Adds another tensor in place.
    constexpr Tensor4& operator+=(const Tensor4& other) noexcept
    {
        data_ += other.data_;
        return *this;
    }

    /// Subtracts another tensor in place.
    constexpr Tensor4& operator-=(const Tensor4& other) noexcept
    {
        data_ -= other.data_;
        return *this;
    }

    /// Scales the tensor in place.
    constexpr Tensor4& operator*=(double scalar) noexcept
    {
        data_ *= scalar;
        return *this;
    }

    /// Product s ℂ of a scalar with a tensor.
    friend constexpr Tensor4 operator*(double s, const Tensor4& t) noexcept { return t * s; }

    // ── Properties ───────────────────────────────────────────────────────────

    /// Whether the Voigt matrix is symmetric, that is ℂ has the major symmetry ℂ_ijkl = ℂ_klij.
    ///
    /// \param tol  absolute tolerance on |ℂ(I, J) − ℂ(J, I)|, in the units of the entries
    /// \return     true when |ℂ(I, J) − ℂ(J, I)| ≤ tol for every I < J
    bool has_major_symmetry(double tol = 1e-12) const noexcept
    {
        for (std::size_t I = 0; I < num_components; ++I)
            for (std::size_t J = I + 1; J < num_components; ++J)
                if (std::abs(data_(I, J) - data_(J, I)) > tol)
                    return false;
        return true;
    }

    /// Trace of the Voigt matrix, Σ_I ℂ(I, I).
    ///
    /// This is the matrix trace. The full contraction ℂ_ijij counts each shear diagonal
    /// entry twice and is a different number.
    constexpr double trace() const noexcept { return data_.trace(); }

    // ── Comparison ───────────────────────────────────────────────────────────

    /// True when the Frobenius norm of the difference of the Voigt matrices is below atol.
    ///
    /// \param other  tensor to compare with
    /// \param atol   absolute tolerance, in the units of the entries
    /// \return       whether the norm of the difference is below atol (strict inequality)
    bool is_close(const Tensor4& other, double atol = 1e-12) const noexcept
    {
        return (data_ - other.data_).norm() < atol;
    }

private:
    matrix_type data_; ///< Voigt matrix, entry (I, J) = ℂ_ijkl
};

// ── Free functions ───────────────────────────────────────────────────────────

/// Product of the Voigt matrix of C with the tensor-shear Voigt vector of e, as C.contract(e).
///
/// See Tensor4::contract for the cases in which the result is the double contraction ℂ : e.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param C     fourth-order tensor
/// \param e     symmetric tensor, tensor shear
/// \return      the symmetric tensor with Voigt vector C.matrix() · e.voigt()
template <std::size_t dim>
constexpr SymmetricTensor2<dim> contract(const Tensor4<dim>& C,
                                         const SymmetricTensor2<dim>& e) noexcept
{
    return C.contract(e);
}

/// Dyadic product A ⊗ B of two symmetric tensors, with (A ⊗ B)_ijkl = A_ij B_kl.
///
/// The Voigt matrix is A.voigt() · B.voigt()ᵀ, which is A ⊗ B in the convention of Tensor4
/// (entry (I, J) = A_ij B_kl). With the identity I it builds ℂ = λ I ⊗ I + 2μ 𝕀ˢʸᵐ.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param A     left factor
/// \param B     right factor
/// \return      A ⊗ B
template <std::size_t dim>
constexpr Tensor4<dim> outer_product(const SymmetricTensor2<dim>& A,
                                     const SymmetricTensor2<dim>& B) noexcept
{
    return Tensor4<dim>{(A.voigt() * B.voigt().transpose()).eval()};
}

} // namespace fall_n::math
