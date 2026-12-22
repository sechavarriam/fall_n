// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// One-dimensional Lagrange polynomial basis on given nodes, fall_n::math::LagrangeBasis1D,
/// and the interpolant built on it, fall_n::math::LagrangeInterpolator1D
/// [Hughes2000_FEMlinearStaticDynamic].

#include <array>
#include <cstddef>
#include <functional>
#include <utility>

namespace fall_n::math {

/// One-dimensional Lagrange basis on n nodes [Hughes2000_FEMlinearStaticDynamic].
///
/// Basis function i is the polynomial of degree n − 1
/// Lᵢ(x) = Π_{j≠i} (x − xⱼ) / (xᵢ − xⱼ), so Lᵢ(xⱼ) = δᵢⱼ and Σᵢ Lᵢ(x) = 1.
/// operator[] and derivative() return callables that capture this basis by pointer, so a
/// callable must not outlive the basis it came from. All members are constexpr.
/// elem::TimoshenkoBeam uses it for the reduced transverse-shear interpolation, and
/// fall_n::geom::LagrangeBasis uses one per axis.
///
/// \tparam n  number of nodes, which is also the number of basis functions
/// \pre       the nodes are pairwise distinct (assumed, not checked). Equal nodes make the
///            evaluation divide by zero.
template <std::size_t n>
class LagrangeBasis1D {

    /// Node coordinates x₀ … x_{n−1}, in the units of the evaluation coordinate x. All
    /// zero after default construction.
    std::array<double, n> nodes_{};

public:
    /// Number of nodes, n, equal to the number of basis functions.
    constexpr std::size_t num_nodes() const noexcept { return n; };
    /// Coordinate xᵢ of node i.
    ///
    /// \param i  node index, i < n (assumed, not checked)
    constexpr double node(std::size_t i) const noexcept { return nodes_[i]; };
    /// Coordinates of all nodes, x₀ … x_{n−1}.
    constexpr const std::array<double, n>& nodes() const noexcept { return nodes_; };

    /// Callable that evaluates the basis function Lᵢ(x) = Π_{j≠i} (x − xⱼ) / (xᵢ − xⱼ).
    ///
    /// \param i  index of the basis function, i < n (assumed, not checked)
    /// \return   a callable double(const double& x). It keeps a pointer to this basis.
    constexpr auto operator[](std::size_t i) const noexcept
    {
        return [this, i](const double& x) {
            // The precondition i < n, stated to the optimizer. Without it GCC reports
            // -Warray-bounds on the paths with i ≥ n, on which every test j ≠ i holds.
            if (i >= n)
                std::unreachable();
            double L_i = 1.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (j != i)
                    L_i *= (x - nodes_[j]) / (nodes_[i] - nodes_[j]);
            }
            return L_i;
        };
    };

    /// Callable that evaluates the derivative dLᵢ/dx of basis function i.
    ///
    /// dLᵢ/dx = Σ_{j≠i} Π_{k≠i,j} (x − x_k) / Π_{k≠i} (xᵢ − x_k), evaluated term by term.
    ///
    /// \param i  index of the basis function, i < n (assumed, not checked)
    /// \return   a callable double(const double& x), in 1/(units of x). It keeps a pointer to
    ///           this basis.
    constexpr auto derivative(std::size_t i) const noexcept
    {
        return [this, i](const double& x) -> double {
            // The precondition i < n, stated to the optimizer (see operator[]).
            if (i >= n)
                std::unreachable();
            std::size_t j, k;

            double dL_i{0.0};
            double num{1.0};
            double den{1.0};

            for (j = 0; j < n; ++j) {
                if (j != i) {
                    for (k = 0; k < n; ++k) {
                        if (k != i) {
                            den *= (nodes_[i] - nodes_[k]);
                            if (k != j) {
                                num *= (x - nodes_[k]);
                            }
                        }
                    }
                    dL_i += num / den;
                    num = 1.0;
                    den = 1.0;
                }
            }
            return dL_i;
        };
    };

    /// Basis on the given node coordinates.
    ///
    /// \param coords  node coordinates x₀ … x_{n−1}, pairwise distinct
    constexpr LagrangeBasis1D(const std::array<double, n>& coords) noexcept : nodes_{coords} {};
    /// Basis with every node at 0, a placeholder that is replaced by assignment before use.
    constexpr LagrangeBasis1D() noexcept = default;
    /// Destructor, usable in constant expressions.
    constexpr ~LagrangeBasis1D() = default;
};

/// One-dimensional Lagrange interpolant p(x) = Σᵢ fᵢ Lᵢ(x) of values fᵢ at n nodes.
///
/// \tparam n  number of nodes and nodal values
template <std::size_t n>
class LagrangeInterpolator1D {

    using array_type = std::array<double, n>;
    using Basis = fall_n::math::LagrangeBasis1D<n>;

    Basis L{};            ///< Lagrange basis on the interpolation nodes
    array_type values_{}; ///< nodal values fᵢ, in the order of the nodes

public:
    /// Value p(x) = Σᵢ fᵢ Lᵢ(x) of the interpolant.
    ///
    /// \param x  evaluation coordinate, in the units of the nodes
    constexpr double operator()(double x) const noexcept
    {
        double value{0.0};
        for (std::size_t i = 0; i < n; ++i)
            value += values_[i] * L[i](x);
        return value;
    };

    /// Derivative p′(x) = Σᵢ fᵢ Lᵢ′(x) of the interpolant.
    ///
    /// \param x  evaluation coordinate, in the units of the nodes
    constexpr double derivative(const double x) const noexcept
    {
        double value{0.0};
        for (std::size_t i = 0; i < n; ++i)
            value += values_[i] * std::invoke(L.derivative(i), x);

        return value;
    };

    /// Interpolant through the points (xᵢ, yᵢ).
    ///
    /// \param coords  node coordinates xᵢ, pairwise distinct
    /// \param values  nodal values yᵢ
    constexpr LagrangeInterpolator1D(const array_type& coords, const array_type& values) noexcept
        : L{std::forward<const array_type&>(coords)}, values_{values} {};

    /// Interpolant of the nodal values yᵢ on a given basis.
    ///
    /// \param basis   Lagrange basis on the nodes, copied
    /// \param values  nodal values yᵢ
    constexpr LagrangeInterpolator1D(const Basis& basis, const array_type& values) noexcept
        : L{basis}, values_{values} {};

    /// Destructor, usable in constant expressions.
    constexpr ~LagrangeInterpolator1D() {};
};

// =================================================================================================
// =================================================================================================
// =================================================================================================

} // namespace fall_n::math
