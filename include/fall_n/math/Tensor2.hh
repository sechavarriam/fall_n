// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// General second-order tensors of ℝ^dim. Declares the class template Tensor2 (a dense
/// dim × dim tensor held by value in a fixed-size Eigen matrix, dim modelling Embeddable)
/// and free functions for the trace, determinant,
/// inverse, transpose, symmetric, skew and deviatoric parts, double contraction and dyadic
/// product. Typical values are the deformation gradient F = ∂x/∂X, a rotation R, the velocity
/// gradient L and the first Piola–Kirchhoff stress P. SymmetricTensor2 holds symmetric ones.

#include <cstddef>
#include <cmath>
#include <type_traits>

#include <Eigen/Dense>

#include <fall_n/math/Embeddable.hh>

namespace fall_n::math {

/// General (not necessarily symmetric) second-order tensor T of ℝ^dim, stored as a matrix.
///
/// The components T_ij sit in a fixed-size Eigen matrix held by value, with zero-based
/// indices and no heap allocation or virtual functions. Copies are independent, so a const
/// object can be read from several threads. There is no Voigt storage here. A symmetric tensor
/// is converted with the SymmetricTensor2(const Tensor2&) constructor.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
template <std::size_t dim>
    requires Embeddable<dim>
class Tensor2 {
public:
    // ── Types ────────────────────────────────────────────────────────────────

    /// Eigen matrix type that stores the dim × dim components T_ij.
    using matrix_type = Eigen::Matrix<double, dim, dim>;
    /// Eigen column-vector type of ℝ^dim, the type of the vectors a tensor acts on.
    using vector_type = Eigen::Matrix<double, dim, 1>;

    static constexpr std::size_t dimension = dim;            ///< spatial dimension dim
    static constexpr std::size_t num_components = dim * dim; ///< stored components, dim²

    // ── Construction ─────────────────────────────────────────────────────────

    /// Zero tensor.
    constexpr Tensor2() noexcept : data_{matrix_type::Zero()} {}

    /// Tensor whose components T_ij are the entries m(i, j) of an Eigen expression.
    ///
    /// \tparam Derived  Eigen expression type assignable to matrix_type
    /// \param m         dim × dim component matrix
    /// \pre             m is dim × dim (a compile-time error for fixed-size expressions,
    ///                  an Eigen debug assertion for dynamic-size ones)
    template <typename Derived>
    constexpr explicit Tensor2(const Eigen::MatrixBase<Derived>& m) noexcept : data_{m}
    {
    }

    /// Identity tensor I, with components δ_ij.
    static constexpr Tensor2 identity() noexcept
    {
        Tensor2 t;
        t.data_ = matrix_type::Identity();
        return t;
    }

    /// Zero tensor.
    static constexpr Tensor2 zero() noexcept { return Tensor2{}; }

    /// Dyadic product a ⊗ b, the rank-one tensor with components (a ⊗ b)_ij = a_i b_j.
    ///
    /// \param a  left vector
    /// \param b  right vector
    /// \return   a ⊗ b = a bᵀ
    static constexpr Tensor2 dyadic(const vector_type& a, const vector_type& b) noexcept
    {
        return Tensor2{a * b.transpose()};
    }

    // ── Element access ───────────────────────────────────────────────────────

    /// Component T_ij, zero-based. Indices are checked only by Eigen debug assertions.
    constexpr double operator()(std::size_t i, std::size_t j) const noexcept { return data_(i, j); }
    /// Writable reference to the component T_ij, zero-based, checked as the const overload.
    constexpr double& operator()(std::size_t i, std::size_t j) noexcept { return data_(i, j); }

    /// Component matrix, read-only.
    constexpr const matrix_type& matrix() const noexcept { return data_; }

    /// Component matrix, writable. Writes change the tensor.
    constexpr matrix_type& matrix() noexcept { return data_; }

    // ── Fundamental tensor operations ────────────────────────────────────────

    /// Trace tr T = T_ii.
    constexpr double trace() const noexcept { return data_.trace(); }

    /// Determinant det T. For a deformation gradient this is J = det F.
    constexpr double determinant() const noexcept { return data_.determinant(); }

    /// Transpose Tᵀ, with (Tᵀ)_ij = T_ji.
    constexpr Tensor2 transpose() const noexcept { return Tensor2{data_.transpose()}; }

    /// Inverse T⁻¹.
    ///
    /// \pre  T is nonsingular (assumed, not checked). A singular T gives non-finite components.
    Tensor2 inverse() const noexcept { return Tensor2{data_.inverse()}; }

    /// Inverse transpose T⁻ᵀ = (T⁻¹)ᵀ = (Tᵀ)⁻¹, for example F⁻ᵀ in P = J σ F⁻ᵀ.
    ///
    /// \pre  T is nonsingular (assumed, not checked).
    Tensor2 inverse_transpose() const noexcept { return Tensor2{data_.inverse().transpose()}; }

    /// Frobenius norm ‖T‖ = √(T : T) = √(Σ T_ij²).
    double norm() const noexcept { return data_.norm(); }

    /// Double contraction A : B = A_ij B_ij = tr(Aᵀ B) of this tensor A with B.
    ///
    /// \param other  second factor B
    /// \return       the scalar A : B
    constexpr double double_contract(const Tensor2& other) const noexcept
    {
        // A:B = tr(A^T B) for general tensors
        double result = 0.0;
        for (std::size_t i = 0; i < dim; ++i)
            for (std::size_t j = 0; j < dim; ++j)
                result += data_(i, j) * other.data_(i, j);
        return result;
    }

    /// Symmetric part sym T = ½(T + Tᵀ), returned as a Tensor2.
    constexpr Tensor2 symmetric_part() const noexcept
    {
        return Tensor2{0.5 * (data_ + data_.transpose())};
    }

    /// Skew-symmetric part skw T = ½(T − Tᵀ).
    constexpr Tensor2 skew_part() const noexcept
    {
        return Tensor2{0.5 * (data_ - data_.transpose())};
    }

    /// Deviatoric part dev T = T − (tr T / dim) I.
    ///
    /// The spherical part uses the trace over dim, so for dim < 3 this is the deviator of the
    /// dim × dim tensor and not of a three-dimensional state.
    constexpr Tensor2 deviatoric() const noexcept
    {
        return Tensor2{data_ - (trace() / static_cast<double>(dim)) * matrix_type::Identity()};
    }

    // ── Tensor product (composition) ─────────────────────────────────────────

    /// Composition A · B, with (A · B)_ij = A_ik B_kj.
    ///
    /// \param other  right factor B
    /// \return       the product of this tensor A with B
    constexpr Tensor2 dot(const Tensor2& other) const noexcept
    {
        return Tensor2{data_ * other.data_};
    }

    /// Action T · v on a vector, with (T · v)_i = T_ij v_j.
    ///
    /// \param v  vector of ℝ^dim
    /// \return   the image of v
    constexpr vector_type dot(const vector_type& v) const noexcept { return data_ * v; }

    // ── Arithmetic operators ─────────────────────────────────────────────────

    /// Component-wise sum.
    constexpr Tensor2 operator+(const Tensor2& other) const noexcept
    {
        return Tensor2{(data_ + other.data_).eval()};
    }

    /// Component-wise difference.
    constexpr Tensor2 operator-(const Tensor2& other) const noexcept
    {
        return Tensor2{(data_ - other.data_).eval()};
    }

    /// Product with a scalar.
    constexpr Tensor2 operator*(double scalar) const noexcept
    {
        return Tensor2{(data_ * scalar).eval()};
    }

    /// Division by a scalar. A zero scalar is not checked and gives non-finite components.
    constexpr Tensor2 operator/(double scalar) const noexcept
    {
        return Tensor2{(data_ / scalar).eval()};
    }

    /// Adds another tensor in place.
    constexpr Tensor2& operator+=(const Tensor2& other) noexcept
    {
        data_ += other.data_;
        return *this;
    }

    /// Subtracts another tensor in place.
    constexpr Tensor2& operator-=(const Tensor2& other) noexcept
    {
        data_ -= other.data_;
        return *this;
    }

    /// Scales the tensor in place.
    constexpr Tensor2& operator*=(double scalar) noexcept
    {
        data_ *= scalar;
        return *this;
    }

    /// Negation −T.
    constexpr Tensor2 operator-() const noexcept { return Tensor2{(-data_).eval()}; }

    /// Product s T of a scalar with a tensor.
    friend constexpr Tensor2 operator*(double s, const Tensor2& t) noexcept { return t * s; }

    // ── Comparison ───────────────────────────────────────────────────────────

    /// True when the Frobenius norm of the difference is below a tolerance, ‖A − B‖ < atol.
    ///
    /// \param other  tensor B to compare with this tensor A
    /// \param atol   absolute tolerance on ‖A − B‖, in the units of the components
    /// \return       whether ‖A − B‖ < atol (strict inequality)
    bool is_close(const Tensor2& other, double atol = 1e-12) const noexcept
    {
        return (data_ - other.data_).norm() < atol;
    }

    // ── Invariants ───────────────────────────────────────────────────────────
    //
    // For dim = 3, I₁, I₂ and I₃ are the coefficients of the characteristic polynomial
    // λ³ − I₁ λ² + I₂ λ − I₃ = 0. They are invariant under rotations and are the arguments of
    // isotropic constitutive functions.

    /// First principal invariant I₁ = tr T.
    constexpr double I1() const noexcept { return trace(); }

    /// Second principal invariant I₂ = ½[(tr T)² − tr(T²)].
    ///
    /// For dim = 2 it equals det T and for dim = 1 it is zero.
    constexpr double I2() const noexcept
    {
        const double tr = trace();
        const double trT2 = (data_ * data_).trace();
        return 0.5 * (tr * tr - trT2);
    }

    /// Third principal invariant I₃ = det T.
    constexpr double I3() const noexcept { return determinant(); }

private:
    matrix_type data_; ///< components T_ij
};

// ── Free functions ───────────────────────────────────────────────────────────

/// Trace tr T = T_ii, the free form of Tensor2::trace().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     tensor
template <std::size_t dim>
constexpr double trace(const Tensor2<dim>& T) noexcept
{
    return T.trace();
}

/// Determinant det T, the free form of Tensor2::determinant().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     tensor
template <std::size_t dim>
constexpr double det(const Tensor2<dim>& T) noexcept
{
    return T.determinant();
}

/// Inverse T⁻¹, the free form of Tensor2::inverse().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     tensor
/// \pre         T is nonsingular (assumed, not checked)
template <std::size_t dim>
Tensor2<dim> inv(const Tensor2<dim>& T) noexcept
{
    return T.inverse();
}

/// Transpose Tᵀ, the free form of Tensor2::transpose().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     tensor
template <std::size_t dim>
constexpr Tensor2<dim> transpose(const Tensor2<dim>& T) noexcept
{
    return T.transpose();
}

/// Symmetric part sym T = ½(T + Tᵀ), returned as a Tensor2.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     tensor
template <std::size_t dim>
constexpr Tensor2<dim> sym(const Tensor2<dim>& T) noexcept
{
    return T.symmetric_part();
}

/// Skew-symmetric part skw T = ½(T − Tᵀ).
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     tensor
template <std::size_t dim>
constexpr Tensor2<dim> skw(const Tensor2<dim>& T) noexcept
{
    return T.skew_part();
}

/// Deviatoric part dev T = T − (tr T / dim) I, the free form of Tensor2::deviatoric().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     tensor
template <std::size_t dim>
constexpr Tensor2<dim> dev(const Tensor2<dim>& T) noexcept
{
    return T.deviatoric();
}

/// Double contraction A : B = A_ij B_ij of two general tensors.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param A     first factor
/// \param B     second factor
/// \return      the scalar A : B
template <std::size_t dim>
constexpr double double_contract(const Tensor2<dim>& A, const Tensor2<dim>& B) noexcept
{
    return A.double_contract(B);
}

/// Dyadic product a ⊗ b = a bᵀ of two vectors of ℝ^dim, the free form of Tensor2::dyadic().
///
/// The parameters are a nested type of Tensor2<dim>, so dim is not deduced from the
/// arguments and the call is written dyadic<dim>(a, b).
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3, given explicitly
/// \param a     left vector
/// \param b     right vector
/// \return      the tensor with components a_i b_j
template <std::size_t dim>
constexpr Tensor2<dim> dyadic(const typename Tensor2<dim>::vector_type& a,
                              const typename Tensor2<dim>::vector_type& b) noexcept
{
    return Tensor2<dim>::dyadic(a, b);
}

} // namespace fall_n::math
