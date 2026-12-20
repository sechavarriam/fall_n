// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Symmetric second-order tensors of ℝ^dim stored as Voigt vectors.
/// Declares voigt_size and the class template SymmetricTensor2, which keeps the voigt_size<dim>()
/// independent components with tensor shear (no factor 2) and provides the Voigt index maps,
/// conversion to and from engineering shear, closed-form trace, determinant, norm, inverse and
/// invariants, the spherical and deviatoric parts, the eigensystem and isotropic tensor
/// functions (square root, logarithm, exponential, power).

#include <cstddef>
#include <cmath>
#include <array>

#include <Eigen/Dense>

#include <fall_n/math/Tensor2.hh>

namespace fall_n::math {

/// Number of independent components of a symmetric dim × dim tensor, dim(dim + 1)/2.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
/// \return      1, 3 or 6 for dim = 1, 2, 3, evaluated at compile time (consteval)
template <std::size_t dim>
    requires Embeddable<dim>
consteval std::size_t voigt_size()
{
    if constexpr (dim == 1)
        return 1;
    if constexpr (dim == 2)
        return 3;
    if constexpr (dim == 3)
        return 6;
}

/// Symmetric second-order tensor T = Tᵀ of ℝ^dim, stored as its Voigt vector.
///
/// The storage holds tensor components, with no factor 2 on shear, in the Voigt order
/// dim = 1 {T₁₁}, dim = 2 {T₁₁, T₂₂, T₁₂}, dim = 3 {T₁₁, T₂₂, T₃₃, T₂₃, T₁₃, T₁₂}.
/// The dim diagonal components come first. VoigtVector<N> of the materials module uses the
/// same order. Strain<N> holds engineering shear γ_ij = 2ε_ij, so a strain is exchanged
/// through voigt_engineering() and set_voigt_engineering().
///
/// The trace, determinant, norm, invariants, double contraction and inverse work on the Voigt
/// components in closed form. matrix() expands the tensor into a dim × dim copy, which the
/// eigensystem and products with a deformation gradient use. The type is a value type with
/// no heap allocation.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (models Embeddable)
template <std::size_t dim>
    requires Embeddable<dim>
class SymmetricTensor2 {
public:
    // ── Types and constants ──────────────────────────────────────────────────

    static constexpr std::size_t dimension = dim; ///< spatial dimension dim
    /// Number of stored Voigt components, voigt_size<dim>() (1, 3 or 6).
    static constexpr std::size_t num_components = voigt_size<dim>();
    static constexpr std::size_t num_full_comp = dim * dim; ///< entries of the full matrix, dim²

    /// Eigen column vector of the num_components Voigt components, tensor shear.
    using voigt_type = Eigen::Matrix<double, num_components, 1>;
    /// Eigen dim × dim matrix type of the expanded tensor, returned by matrix().
    using matrix_type = Eigen::Matrix<double, dim, dim>;
    /// Eigen column-vector type of ℝ^dim, the type of the eigenvectors.
    using vector_type = Eigen::Matrix<double, dim, 1>;

    // ── Voigt index maps ─────────────────────────────────────────────────────

    /// Voigt index k of the tensor component (i, j). The map is symmetric in i and j.
    ///
    /// For dim = 3 the map is (0,0)→0, (1,1)→1, (2,2)→2, (1,2)→3, (0,2)→4, (0,1)→5.
    /// For dim = 2 it is (0,0)→0, (1,1)→1, (0,1)→2, and for dim = 1 it is (0,0)→0.
    ///
    /// \param i  zero-based row index
    /// \param j  zero-based column index
    /// \return   the Voigt index k, 0 ≤ k < num_components
    /// \pre      i < dim and j < dim (assumed, not checked)
    static constexpr std::size_t voigt_index(std::size_t i, std::size_t j) noexcept
    {
        // Ensure i ≤ j for the lookup
        if (i > j) {
            auto tmp = i;
            i = j;
            j = tmp;
        }

        if constexpr (dim == 1) {
            return 0;
        } else if constexpr (dim == 2) {
            // (0,0)→0  (1,1)→1  (0,1)→2
            if (i == j)
                return i;
            return 2; // (0,1) → 2
        } else if constexpr (dim == 3) {
            // (0,0)→0  (1,1)→1  (2,2)→2  (1,2)→3  (0,2)→4  (0,1)→5
            if (i == j)
                return i;
            // Off-diagonal: (i,j) with i<j
            if (i == 1 && j == 2)
                return 3;
            if (i == 0 && j == 2)
                return 4;
            if (i == 0 && j == 1)
                return 5;
            return 0; // unreachable
        }
    }

    /// Tensor indices (i, j), with i ≤ j, of the Voigt index k. Inverse of voigt_index().
    ///
    /// \param k  Voigt index
    /// \return   the zero-based pair (i, j) with i ≤ j
    /// \pre      k < num_components (assumed, not checked)
    static constexpr std::pair<std::size_t, std::size_t> tensor_indices(std::size_t k) noexcept
    {
        if constexpr (dim == 1) {
            return {0, 0};
        } else if constexpr (dim == 2) {
            constexpr std::pair<std::size_t, std::size_t> map[3] = {{0, 0}, {1, 1}, {0, 1}};
            return map[k];
        } else if constexpr (dim == 3) {
            constexpr std::pair<std::size_t, std::size_t> map[6] = {{0, 0}, {1, 1}, {2, 2},
                                                                    {1, 2}, {0, 2}, {0, 1}};
            return map[k];
        }
    }

    /// Whether the Voigt index k is a diagonal (normal) component, that is k < dim.
    ///
    /// \param k  Voigt index, k < num_components (assumed, not checked)
    static constexpr bool is_diagonal(std::size_t k) noexcept
    {
        auto [i, j] = tensor_indices(k);
        return i == j;
    }

    // ── Construction ─────────────────────────────────────────────────────────

    /// Zero tensor.
    constexpr SymmetricTensor2() noexcept : voigt_{voigt_type::Zero()} {}

    /// Tensor from a Voigt vector of tensor components, with no factor 2 on shear.
    ///
    /// \tparam Derived  Eigen expression type assignable to voigt_type
    /// \param v         Voigt vector with num_components entries
    template <typename Derived>
    constexpr explicit SymmetricTensor2(const Eigen::MatrixBase<Derived>& v) noexcept : voigt_{v}
    {
    }

    /// Symmetric part sym T = ½(T + Tᵀ) of a general tensor. The skew part is discarded.
    ///
    /// \param T  general second-order tensor
    constexpr explicit SymmetricTensor2(const Tensor2<dim>& T) noexcept
    {
        auto S = T.symmetric_part();
        for (std::size_t k = 0; k < num_components; ++k) {
            auto [i, j] = tensor_indices(k);
            voigt_[k] = S(i, j);
        }
    }

    /// Identity tensor I, with components δ_ij.
    static constexpr SymmetricTensor2 identity() noexcept
    {
        SymmetricTensor2 t;
        for (std::size_t i = 0; i < dim; ++i)
            t.voigt_[i] = 1.0;
        return t;
    }

    /// Zero tensor.
    static constexpr SymmetricTensor2 zero() noexcept { return SymmetricTensor2{}; }

    /// Tensor from its num_components components in Voigt order, with tensor shear.
    ///
    /// For dim = 3 the order is (T₁₁, T₂₂, T₃₃, T₂₃, T₁₃, T₁₂). The constructor is not
    /// explicit, so for dim = 1 it also converts a single scalar implicitly.
    ///
    /// \tparam Args  num_components types that static_cast<double> accepts
    /// \param args   components in Voigt order
    template <typename... Args>
        requires(sizeof...(Args) == num_components)
    constexpr SymmetricTensor2(Args... args) noexcept
    {
        double vals[] = {static_cast<double>(args)...};
        for (std::size_t k = 0; k < num_components; ++k)
            voigt_[k] = vals[k];
    }

    // ── Element access ───────────────────────────────────────────────────────

    /// Voigt component k (zero-based, tensor shear). Checked only by Eigen debug assertions.
    constexpr double operator[](std::size_t k) const noexcept { return voigt_[k]; }
    /// Writable reference to the Voigt component k (zero-based, tensor shear).
    constexpr double& operator[](std::size_t k) noexcept { return voigt_[k]; }

    /// Component T_ij = T_ji through the C++23 multidimensional subscript T[i, j].
    ///
    /// The pair (i, j) is mapped with voigt_index(), without forming the dim × dim matrix.
    /// \pre  i < dim and j < dim (assumed, not checked)
    constexpr double operator[](std::size_t i, std::size_t j) const noexcept
    {
        return voigt_[voigt_index(i, j)];
    }
    /// Writable reference to T_ij. T[i, j] and T[j, i] share one storage entry, so a write
    /// through either changes both.
    constexpr double& operator[](std::size_t i, std::size_t j) noexcept
    {
        return voigt_[voigt_index(i, j)];
    }

    /// Component T_ij = T_ji, read-only, mapped with voigt_index().
    ///
    /// \pre  i < dim and j < dim (assumed, not checked)
    constexpr double operator()(std::size_t i, std::size_t j) const noexcept
    {
        return voigt_[voigt_index(i, j)];
    }

    /// Voigt vector of tensor components, with no factor 2 on shear (read-only).
    constexpr const voigt_type& voigt() const noexcept { return voigt_; }
    /// Voigt vector of tensor components, writable. Writes change the tensor.
    constexpr voigt_type& voigt() noexcept { return voigt_; }

    /// Copy of the Voigt vector with engineering shear, the off-diagonal entries doubled.
    ///
    /// For dim = 3 it returns {T₁₁, T₂₂, T₃₃, 2T₂₃, 2T₁₃, 2T₁₂}. A strain tensor ε gives the
    /// engineering strain vector with γ_ij = 2ε_ij, the vector that multiplies a Tensor4
    /// matrix in ℂ : ε and that Strain<N> stores.
    constexpr voigt_type voigt_engineering() const noexcept
    {
        voigt_type v = voigt_;
        for (std::size_t k = dim; k < num_components; ++k)
            v[k] *= 2.0;
        return v;
    }

    /// Sets the tensor from an engineering-shear Voigt vector, halving the off-diagonal entries.
    ///
    /// It inverts voigt_engineering(). After set_voigt_engineering(v), voigt_engineering()
    /// returns v. Use it to read an engineering strain vector {ε₁₁, …, γ₂₃, γ₁₃, γ₁₂}.
    ///
    /// \param v_eng  Voigt vector whose off-diagonal entries are 2T_ij
    constexpr void set_voigt_engineering(const voigt_type& v_eng) noexcept
    {
        voigt_ = v_eng;
        for (std::size_t k = dim; k < num_components; ++k)
            voigt_[k] /= 2.0;
    }

    // ── Conversion to full matrix ────────────────────────────────────────────

    /// Full dim × dim symmetric matrix of the components, computed as a copy.
    ///
    /// The Voigt layout cannot be read as a row-major or column-major dim × dim array, so the
    /// matrix is an expansion and not a view. It serves the eigensystem, conversion to Tensor2
    /// and products with F such as F S Fᵀ. Scalar quantities use the Voigt vector directly.
    constexpr matrix_type matrix() const noexcept
    {
        matrix_type m = matrix_type::Zero();
        for (std::size_t k = 0; k < num_components; ++k) {
            auto [i, j] = tensor_indices(k);
            m(i, j) = voigt_[k];
            m(j, i) = voigt_[k];
        }
        return m;
    }

    /// The same tensor as a general Tensor2<dim>.
    constexpr Tensor2<dim> to_tensor2() const noexcept { return Tensor2<dim>{matrix()}; }

    // ── Fundamental tensor operations ────────────────────────────────────────

    /// Trace tr T = T₁₁ + … + T_dim,dim, the sum of the first dim Voigt components.
    constexpr double trace() const noexcept
    {
        double tr = 0.0;
        for (std::size_t i = 0; i < dim; ++i)
            tr += voigt_[i]; // diagonal components are first
        return tr;
    }

    /// Determinant det T in closed form from the Voigt components.
    ///
    /// For dim = 2 it is T₁₁T₂₂ − T₁₂². For dim = 3 it is T₁₁(T₂₂T₃₃ − T₂₃²)
    /// − T₁₂(T₁₂T₃₃ − T₂₃T₁₃) + T₁₃(T₁₂T₂₃ − T₂₂T₁₃), with the Voigt layout
    /// {T₁₁, T₂₂, T₃₃, T₂₃, T₁₃, T₁₂}.
    constexpr double determinant() const noexcept
    {
        if constexpr (dim == 1) {
            return voigt_[0];
        } else if constexpr (dim == 2) {
            // det = T₁₁·T₂₂ − T₁₂²
            return voigt_[0] * voigt_[1] - voigt_[2] * voigt_[2];
        } else if constexpr (dim == 3) {
            // det = T₁₁(T₂₂·T₃₃ − T₂₃²)
            //     − T₁₂(T₁₂·T₃₃ − T₂₃·T₁₃)
            //     + T₁₃(T₁₂·T₂₃ − T₂₂·T₁₃)
            const double& a = voigt_[0]; // T₁₁
            const double& b = voigt_[1]; // T₂₂
            const double& c = voigt_[2]; // T₃₃
            const double& d = voigt_[3]; // T₂₃
            const double& e = voigt_[4]; // T₁₃
            const double& f = voigt_[5]; // T₁₂
            return a * (b * c - d * d) - f * (f * c - d * e) + e * (f * d - b * e);
        }
    }

    /// Frobenius norm ‖T‖ = √(Σ T_ij²) = √(Σ_diag T_kk² + 2 Σ_offdiag T_k²).
    ///
    /// Off-diagonal Voigt components count twice because T_ij and T_ji share one entry.
    double norm() const noexcept
    {
        double n2 = 0.0;
        for (std::size_t k = 0; k < num_components; ++k) {
            double v = voigt_[k];
            n2 += is_diagonal(k) ? v * v : 2.0 * v * v;
        }
        return std::sqrt(n2);
    }

    /// Double contraction A : B = A_ij B_ij = Σ_diag A_k B_k + 2 Σ_offdiag A_k B_k.
    ///
    /// Both factors hold tensor shear, so the off-diagonal products are doubled here.
    ///
    /// \param other  second factor B
    /// \return       the scalar A : B
    constexpr double double_contract(const SymmetricTensor2& other) const noexcept
    {
        double result = 0.0;
        for (std::size_t k = 0; k < num_components; ++k) {
            double factor = is_diagonal(k) ? 1.0 : 2.0;
            result += factor * voigt_[k] * other.voigt_[k];
        }
        return result;
    }

    /// Spherical part (tr T / dim) I.
    ///
    /// The trace is divided by dim, so for dim < 3 this is the spherical part of the
    /// dim × dim tensor and not of a three-dimensional state.
    constexpr SymmetricTensor2 spherical() const noexcept
    {
        return identity() * (trace() / static_cast<double>(dim));
    }

    /// Deviatoric part dev T = T − (tr T / dim) I.
    constexpr SymmetricTensor2 deviatoric() const noexcept { return *this - spherical(); }

    /// Inverse T⁻¹ in closed form, adj(T) / det T, without forming the matrix.
    ///
    /// For dim = 3 with T = [a f e; f b d; e d c] (Voigt {a, b, c, d, e, f}) the adjugate is
    /// symmetric with adj₁₁ = bc − d², adj₂₂ = ac − e², adj₃₃ = ab − f², adj₂₃ = ef − ad,
    /// adj₁₃ = fd − be and adj₁₂ = de − fc.
    ///
    /// \pre  T is nonsingular (assumed, not checked). det T = 0 gives non-finite components.
    constexpr SymmetricTensor2 inverse() const noexcept
    {
        if constexpr (dim == 1) {
            SymmetricTensor2 r;
            r.voigt_[0] = 1.0 / voigt_[0];
            return r;
        } else if constexpr (dim == 2) {
            // [T₂₂, −T₁₂; −T₁₂, T₁₁] / det
            const double inv_det = 1.0 / determinant();
            SymmetricTensor2 r;
            r.voigt_[0] = voigt_[1] * inv_det;  // T₂₂ / det
            r.voigt_[1] = voigt_[0] * inv_det;  // T₁₁ / det
            r.voigt_[2] = -voigt_[2] * inv_det; // −T₁₂ / det
            return r;
        } else if constexpr (dim == 3) {
            // Closed-form adjugate / det for the 3×3 symmetric matrix:
            //
            //      M = [a  f  e]       Voigt: {a, b, c, d, e, f}
            //          [f  b  d]                T₁₁ T₂₂ T₃₃ T₂₃ T₁₃ T₁₂
            //          [e  d  c]                [0] [1]  [2] [3]  [4] [5]
            //
            //  M⁻¹ = (1/det) · adj(M), with adj(M) symmetric:
            //
            //      adj(0,0) = bc − d²       adj(0,1) = de − fc     adj(0,2) = fd − be
            //      adj(1,0) = de − fc       adj(1,1) = ac − e²     adj(1,2) = ef − ad
            //      adj(2,0) = fd − be       adj(2,1) = ef − ad     adj(2,2) = ab − f²
            //
            const double& a = voigt_[0]; // T₁₁
            const double& b = voigt_[1]; // T₂₂
            const double& c = voigt_[2]; // T₃₃
            const double& d = voigt_[3]; // T₂₃
            const double& e = voigt_[4]; // T₁₃
            const double& f = voigt_[5]; // T₁₂

            const double inv_det = 1.0 / determinant();

            SymmetricTensor2 r;
            r.voigt_[0] = (b * c - d * d) * inv_det; // adj(0,0)
            r.voigt_[1] = (a * c - e * e) * inv_det; // adj(1,1)
            r.voigt_[2] = (a * b - f * f) * inv_det; // adj(2,2)
            r.voigt_[3] = (e * f - a * d) * inv_det; // adj(1,2)
            r.voigt_[4] = (f * d - b * e) * inv_det; // adj(0,2)
            r.voigt_[5] = (d * e - f * c) * inv_det; // adj(0,1)
            return r;
        }
    }

    // ── Invariants ───────────────────────────────────────────────────────────
    //
    // For the right Cauchy–Green tensor C = FᵀF the invariants are I₁ = tr C,
    // I₂ = ½[(tr C)² − tr(C²)] and I₃ = det C = J², with J = det F.

    /// First principal invariant I₁ = tr T.
    constexpr double I1() const noexcept { return trace(); }

    /// Second principal invariant I₂ = ½[(tr T)² − tr(T²)], in closed form.
    ///
    /// For dim = 3 it is T₁₁T₂₂ + T₂₂T₃₃ + T₁₁T₃₃ − T₂₃² − T₁₃² − T₁₂². For dim = 2 it is
    /// T₁₁T₂₂ − T₁₂², and for dim = 1 it is zero.
    constexpr double I2() const noexcept
    {
        if constexpr (dim == 1) {
            return 0.0;
        } else if constexpr (dim == 2) {
            // I₂ = T₁₁·T₂₂ − T₁₂²
            return voigt_[0] * voigt_[1] - voigt_[2] * voigt_[2];
        } else if constexpr (dim == 3) {
            // I₂ = T₁₁T₂₂ + T₂₂T₃₃ + T₁₁T₃₃ − T₂₃² − T₁₃² − T₁₂²
            return voigt_[0] * voigt_[1] + voigt_[1] * voigt_[2] + voigt_[0] * voigt_[2] -
                   voigt_[3] * voigt_[3] - voigt_[4] * voigt_[4] - voigt_[5] * voigt_[5];
        }
    }

    /// Third principal invariant I₃ = det T.
    constexpr double I3() const noexcept { return determinant(); }

    // ── Eigenvalue decomposition ─────────────────────────────────────────────

    /// Eigenvalues and unit eigenvectors of a symmetric tensor, T = Σᵢ λᵢ nᵢ ⊗ nᵢ.
    struct Eigensystem {
        /// Eigenvalues λᵢ in ascending order.
        Eigen::Matrix<double, dim, 1> eigenvalues;
        /// Orthonormal eigenvectors nᵢ as columns. Column i belongs to eigenvalues(i).
        Eigen::Matrix<double, dim, dim> eigenvectors;
    };

    /// Spectral decomposition T = Σᵢ λᵢ nᵢ ⊗ nᵢ of the tensor.
    ///
    /// Computed with Eigen::SelfAdjointEigenSolver on matrix(). The eigenvalues come in
    /// ascending order. The solver status is not checked, so non-finite input gives
    /// unspecified values. For C = FᵀF the eigenvalues are the squared principal stretches.
    ///
    /// \return  the eigenvalues and eigenvectors
    Eigensystem eigensystem() const
    {
        Eigen::SelfAdjointEigenSolver<matrix_type> solver(matrix());
        return {solver.eigenvalues(), solver.eigenvectors()};
    }

    /// Eigenvalues only, in ascending order, without the eigenvectors.
    Eigen::Matrix<double, dim, 1> eigenvalues() const
    {
        Eigen::SelfAdjointEigenSolver<matrix_type> solver(matrix(), Eigen::EigenvaluesOnly);
        return solver.eigenvalues();
    }

    // ── Tensor functions via spectral decomposition ──────────────────────────

    /// Isotropic tensor function f(T) = Σᵢ f(λᵢ) nᵢ ⊗ nᵢ of a scalar map f.
    ///
    /// Applies f to each eigenvalue of eigensystem() and rebuilds the tensor from the
    /// eigenvectors. The result keeps the symmetric part of the sum, which removes round-off
    /// asymmetry. sqrt(), log(), exp() and pow() call it with their scalar functions.
    ///
    /// \tparam Fn  callable with signature double(double)
    /// \param f    scalar function applied to each eigenvalue
    /// \return     f(T)
    /// \pre        every eigenvalue is in the domain of f (assumed, not checked)
    template <class Fn>
    SymmetricTensor2 map_eigenvalues(Fn f) const
    {
        auto [evals, evecs] = eigensystem();
        matrix_type result = matrix_type::Zero();
        for (std::size_t i = 0; i < dim; ++i) {
            vector_type ni = evecs.col(i);
            result += f(evals[i]) * ni * ni.transpose();
        }
        return SymmetricTensor2{Tensor2<dim>{result}};
    }

    /// Square root T^{1/2} = Σᵢ √λᵢ nᵢ ⊗ nᵢ, for example U = C^{1/2}.
    ///
    /// \pre  T is positive semidefinite (assumed). A negative eigenvalue gives NaN.
    SymmetricTensor2 sqrt() const
    {
        return map_eigenvalues([](double l) { return std::sqrt(l); });
    }

    /// Natural logarithm ln T = Σᵢ ln λᵢ nᵢ ⊗ nᵢ.
    ///
    /// The Hencky strain is E_H = ½ ln C with C = FᵀF.
    /// \pre  T is positive definite (assumed). A non-positive eigenvalue gives NaN or −∞.
    SymmetricTensor2 log() const
    {
        return map_eigenvalues([](double l) { return std::log(l); });
    }

    /// Exponential exp T = Σᵢ exp(λᵢ) nᵢ ⊗ nᵢ.
    SymmetricTensor2 exp() const
    {
        return map_eigenvalues([](double l) { return std::exp(l); });
    }

    /// Power T^α = Σᵢ λᵢ^α nᵢ ⊗ nᵢ.
    ///
    /// \param alpha  exponent α [-]
    /// \pre          T is positive definite when α is not an integer (assumed, not checked)
    SymmetricTensor2 pow(double alpha) const
    {
        return map_eigenvalues([alpha](double l) { return std::pow(l, alpha); });
    }

    // ── Arithmetic operators ─────────────────────────────────────────────────

    /// Component-wise sum.
    constexpr SymmetricTensor2 operator+(const SymmetricTensor2& other) const noexcept
    {
        SymmetricTensor2 r;
        r.voigt_ = voigt_ + other.voigt_;
        return r;
    }

    /// Component-wise difference.
    constexpr SymmetricTensor2 operator-(const SymmetricTensor2& other) const noexcept
    {
        SymmetricTensor2 r;
        r.voigt_ = voigt_ - other.voigt_;
        return r;
    }

    /// Product with a scalar.
    constexpr SymmetricTensor2 operator*(double scalar) const noexcept
    {
        SymmetricTensor2 r;
        r.voigt_ = voigt_ * scalar;
        return r;
    }

    /// Division by a scalar. A zero scalar is not checked and gives non-finite components.
    constexpr SymmetricTensor2 operator/(double scalar) const noexcept
    {
        SymmetricTensor2 r;
        r.voigt_ = voigt_ / scalar;
        return r;
    }

    /// Adds another tensor in place.
    constexpr SymmetricTensor2& operator+=(const SymmetricTensor2& other) noexcept
    {
        voigt_ += other.voigt_;
        return *this;
    }

    /// Subtracts another tensor in place.
    constexpr SymmetricTensor2& operator-=(const SymmetricTensor2& other) noexcept
    {
        voigt_ -= other.voigt_;
        return *this;
    }

    /// Scales the tensor in place.
    constexpr SymmetricTensor2& operator*=(double scalar) noexcept
    {
        voigt_ *= scalar;
        return *this;
    }

    /// Negation −T.
    constexpr SymmetricTensor2 operator-() const noexcept
    {
        return SymmetricTensor2{(-voigt_).eval()};
    }

    /// Product s T of a scalar with a tensor.
    friend constexpr SymmetricTensor2 operator*(double s, const SymmetricTensor2& t) noexcept
    {
        return t * s;
    }

    // ── Comparison ───────────────────────────────────────────────────────────

    /// True when the Euclidean norm of the difference of the Voigt vectors is below atol.
    ///
    /// Each off-diagonal component counts once, so the measure is not the Frobenius norm
    /// ‖A − B‖ of norm(), which counts it twice.
    ///
    /// \param other  tensor B to compare with this tensor A
    /// \param atol   absolute tolerance, in the units of the components
    /// \return       whether |A.voigt() − B.voigt()| < atol (strict inequality)
    bool is_close(const SymmetricTensor2& other, double atol = 1e-12) const noexcept
    {
        return (voigt_ - other.voigt_).norm() < atol;
    }

private:
    voigt_type voigt_; ///< Voigt components, tensor shear (no factor 2)
};

// ── Free functions ───────────────────────────────────────────────────────────

/// Trace tr T of a symmetric tensor, the free form of SymmetricTensor2::trace().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     symmetric tensor
template <std::size_t dim>
constexpr double trace(const SymmetricTensor2<dim>& T) noexcept
{
    return T.trace();
}

/// Determinant det T of a symmetric tensor, the free form of SymmetricTensor2::determinant().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     symmetric tensor
template <std::size_t dim>
constexpr double det(const SymmetricTensor2<dim>& T) noexcept
{
    return T.determinant();
}

/// Inverse T⁻¹ of a symmetric tensor, the free form of SymmetricTensor2::inverse().
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     symmetric tensor
/// \pre         T is nonsingular (assumed, not checked)
template <std::size_t dim>
SymmetricTensor2<dim> inv(const SymmetricTensor2<dim>& T) noexcept
{
    return T.inverse();
}

/// Deviatoric part dev T = T − (tr T / dim) I of a symmetric tensor.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param T     symmetric tensor
template <std::size_t dim>
constexpr SymmetricTensor2<dim> dev(const SymmetricTensor2<dim>& T) noexcept
{
    return T.deviatoric();
}

/// Double contraction A : B = A_ij B_ij of two symmetric tensors.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3
/// \param A     first factor
/// \param B     second factor
/// \return      the scalar A : B, with the off-diagonal products counted twice
template <std::size_t dim>
constexpr double double_contract(const SymmetricTensor2<dim>& A,
                                 const SymmetricTensor2<dim>& B) noexcept
{
    return A.double_contract(B);
}

} // namespace fall_n::math
