// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// VoigtVector<N>, the fixed-size carrier of the N independent components of a symmetric
/// second-order tensor in Voigt notation [Belytschko2014_NonlinearFEM], with a scalar
/// specialization for N = 1. Strain<N> and Stress<N> derive from it.

#include <array>
#include <cstddef>
#include <utility>

#include <Eigen/Dense>

namespace fall_n::mat {

/// The N independent components of a symmetric second-order tensor in Voigt notation.
///
/// N ∈ {1, 3, 6} corresponds to the spatial dimension 1, 2 or 3. The component order is a
/// convention shared by every law, element and exporter of the library:
///
///  - N = 1: (xx)
///  - N = 3: (xx, yy, xy)
///  - N = 6: (xx, yy, zz, yz, xz, xy), that is, indices 3, 4, 5 hold yz, xz, xy.
///
/// The class stores numbers only; whether the shear entries are tensor components (stress) or
/// engineering strains γ_ij = 2ε_ij (Strain) is a convention of the derived type. N = 1 has its
/// own specialization that stores a scalar.
///
/// \tparam N  number of independent components, 1, 3 or 6.
template <std::size_t N>
    requires(N == 1 || N == 3 || N == 6)
class VoigtVector {
public:
    /// Number of independent components N.
    static constexpr std::size_t num_components{N};
    /// Spatial dimension d of the tensor: 1, 2 or 3 for N = 1, 3 or 6.
    static constexpr std::size_t dim{[]() {
        if constexpr (N == 1)
            return 1;
        else if constexpr (N == 3)
            return 2;
        else if constexpr (N == 6)
            return 3;
        else
            return std::unreachable();
    }()};

private:
    /// d × d matrix that holds the tensor rebuilt by matrix().
    using matrix_type = Eigen::Matrix<double, dim, dim>;
    /// Column of the N components.
    using vector_type = Eigen::Matrix<double, N, 1>;

    /// Components in Voigt order, zero on construction.
    vector_type components_ = vector_type::Zero();

public:
    /// Component i in Voigt order, writable.
    /// \pre i < N (not checked).
    constexpr double& operator[](std::size_t i) { return components_[i]; }
    /// Component i in Voigt order.
    /// \pre i < N (not checked).
    constexpr double operator[](std::size_t i) const { return components_[i]; }

    /// Read-only view of the N components.
    ///
    /// Defined for lvalues only: the view refers to the object's own storage, so the overload
    /// for rvalues is deleted to reject a view of a temporary (for example of a state returned
    /// by value) that would dangle.
    Eigen::Ref<const vector_type> components() const& { return components_; }
    /// Deleted: a view of a temporary would dangle.
    Eigen::Ref<const vector_type> components() const&& = delete;

    /// Pointer to the N contiguous components, for lvalues only (valid while the object lives).
    const double* data() const& { return components_.data(); }
    /// Deleted: a pointer into a temporary would dangle.
    const double* data() const&& = delete;

    /// Symmetric d × d matrix whose entries are the components, with no factor on the shear
    /// entries.
    ///
    /// For a stress the result is the stress tensor. For a Strain, whose shear entries are
    /// engineering strains, the off-diagonal entries of the result are γ_ij = 2ε_ij, so the
    /// result is not the strain tensor.
    constexpr matrix_type matrix() const
    {
        matrix_type m = matrix_type::Zero();
        if constexpr (dim == 1) {
            m(0, 0) = components_[0];
            return m;
        } else if constexpr (dim == 2) {
            // clang-format off: one matrix row per line
            m << components_[0], components_[2],
                 components_[2], components_[1];
            // clang-format on
            return m;
        } else if constexpr (dim == 3) {
            // clang-format off: one matrix row per line
            m << components_[0], components_[5], components_[4],
                 components_[5], components_[1], components_[3],
                 components_[4], components_[3], components_[2];
            // clang-format on
            return m;
        }
    };

    /// Read-only view of the N components, for lvalues only; same as components().
    Eigen::Ref<const vector_type> vector() const& { return components_; }
    /// Deleted: a view of a temporary would dangle.
    Eigen::Ref<const vector_type> vector() const&& = delete;

    /// Overwrites the N components with an Eigen column vector in Voigt order.
    /// \param v  components in Voigt order.
    /// \pre v has N rows and one column (checked by Eigen).
    template <typename Derived>
    constexpr void set_components(const Eigen::MatrixBase<Derived>& v)
    {
        components_ = v;
    }

    /// Same as set_components.
    /// \param v  components in Voigt order.
    template <typename Derived>
    constexpr void set_vector(const Eigen::MatrixBase<Derived>& v)
    {
        set_components(v);
    }

    /// Copies the components of e.
    constexpr VoigtVector(const VoigtVector<N>& e) : components_{e.components_} {};
    /// Takes the components of e.
    constexpr VoigtVector(VoigtVector<N>&& e) : components_{std::move(e.components_)} {};

    /// Copies the components of e.
    constexpr VoigtVector& operator=(const VoigtVector<N>& e)
    {
        components_ = e.components_;
        return *this;
    }

    /// Takes the components of e.
    constexpr VoigtVector& operator=(VoigtVector<N>&& e)
    {
        components_ = std::move(e.components_);
        return *this;
    }

    /// Builds the vector from its N components in Voigt order.
    /// \param s  one value per component, each convertible to double.
    template <typename... S>
        requires(sizeof...(S) == N)
    VoigtVector(S... s) : components_{s...}
    {
    }

    /// All components zero.
    VoigtVector() = default;
    /// Trivial destructor.
    ~VoigtVector() = default;
};

/// Voigt carrier of a one-dimensional tensor: a single component xx stored as a double.
///
/// The interface mirrors the general template with scalars in place of Eigen vectors:
/// components() and vector() return a double, set_components() takes a double or a 1 × 1 Eigen
/// expression, and there is no matrix().
template <>
class VoigtVector<1> {
public:
    /// Number of components, 1.
    static constexpr std::size_t num_components{1};
    /// Spatial dimension, 1.
    static constexpr std::size_t dim{1};

private:
    /// The single component xx, zero on construction.
    double component_ = 0.0;

public:
    /// The single component, writable; the index is ignored.
    constexpr double& operator[](std::size_t i [[maybe_unused]]) { return component_; }
    /// The single component; the index is ignored.
    constexpr double operator[](std::size_t i [[maybe_unused]]) const { return component_; }
    /// The single component, by value.
    constexpr double components() const { return component_; }
    /// The single component, by value; same as components().
    constexpr double vector() const { return component_; }
    /// Pointer to the single component, for lvalues only (valid while the object lives).
    const double* data() const& { return &component_; }
    /// Deleted: a pointer into a temporary would dangle.
    const double* data() const&& = delete;
    /// Overwrites the single component with v.
    constexpr void set_components(double v) { component_ = v; };
    /// Overwrites the single component with the entry of a 1 × 1 Eigen expression, so that code
    /// written for N components also serves N = 1.
    /// \param v  expression with one row and one column.
    /// \pre v is 1 × 1 (checked by Eigen: at compile time for a fixed size, by assertion in debug
    ///      builds otherwise).
    template <typename Derived>
    constexpr void set_components(const Eigen::MatrixBase<Derived>& v)
    {
        component_ = v.value();
    }
    /// Same as set_components.
    constexpr void set_vector(double v) { set_components(v); };
    /// Same as set_components.
    template <typename Derived>
    constexpr void set_vector(const Eigen::MatrixBase<Derived>& v)
    {
        set_components(v);
    }

    /// Copies the component of e.
    constexpr VoigtVector(const VoigtVector<1>& e) : component_{e.component_} {};
    /// Takes the component of e.
    constexpr VoigtVector(VoigtVector<1>&& e) : component_{std::move(e.component_)} {};

    /// Copies the component of e.
    constexpr VoigtVector& operator=(const VoigtVector<1>& e)
    {
        component_ = e.component_;
        return *this;
    }

    /// Takes the component of e.
    constexpr VoigtVector& operator=(VoigtVector<1>&& e)
    {
        component_ = std::move(e.component_);
        return *this;
    }

    /// Builds the vector from its single component s; the conversion from double is implicit.
    VoigtVector(double s) : component_{s} {};
    /// Component zero.
    VoigtVector() = default;
    /// Trivial destructor.
    ~VoigtVector() = default;
};

} // namespace fall_n::mat
