// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Lagrange polynomial bases on given nodes and interpolators built on them.
/// fall_n::math::LagrangeBasis1D is the one-dimensional basis on nPoints nodes.
/// fall_n::geom::LagrangeBasis is its tensor product on a grid of N₀ × N₁ × … nodes and
/// gives the reference shape functions of Lagrangian cells. fall_n::math::LagrangeInterpolator1D
/// and fall_n::geom::LagrangeInterpolator interpolate nodal values with these bases.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <ranges>

#include <tuple>
#include <utility>
#include <functional>

#include <fall_n/util/index.hh>

namespace fall_n::math {

/// One-dimensional Lagrange basis on nPoints nodes [Hughes2000_FEMlinearStaticDynamic].
///
/// Basis function i is the polynomial of degree nPoints − 1
/// Lᵢ(x) = Π_{j≠i} (x − xⱼ) / (xᵢ − xⱼ), so Lᵢ(xⱼ) = δᵢⱼ and Σᵢ Lᵢ(x) = 1.
/// operator[] and derivative() return callables that capture this basis by pointer, so a
/// callable must not outlive the basis it came from. All members are constexpr.
/// elem::TimoshenkoBeam uses it for the reduced transverse-shear interpolation, and
/// fall_n::geom::LagrangeBasis uses one per axis.
///
/// \tparam nPoints  number of nodes, which is also the number of basis functions
/// \pre             the nodes are pairwise distinct (assumed, not checked). Equal nodes make
///                  the evaluation divide by zero.
template <std::size_t nPoints>
class LagrangeBasis1D {

    /// Node coordinates x₀ … x_{nPoints−1}, in the units of the evaluation coordinate x. All
    /// zero after default construction.
    std::array<double, nPoints> nodes_{};

public:
    /// Number of nodes, nPoints, equal to the number of basis functions.
    constexpr std::size_t num_nodes() const noexcept { return nPoints; };
    /// Coordinate xᵢ of node i.
    ///
    /// \param i  node index, i < nPoints (assumed, not checked)
    constexpr double node(std::size_t i) const noexcept { return nodes_[i]; };
    /// Coordinates of all nodes, x₀ … x_{nPoints−1}.
    constexpr const std::array<double, nPoints>& nodes() const noexcept { return nodes_; };

    /// Callable that evaluates the basis function Lᵢ(x) = Π_{j≠i} (x − xⱼ) / (xᵢ − xⱼ).
    ///
    /// \param i  index of the basis function, i < nPoints (assumed, not checked)
    /// \return   a callable double(const double& x). It keeps a pointer to this basis.
    constexpr auto operator[](std::size_t i) const noexcept
    {
        return [this, i](const double& x) {
            double L_i = 1.0;
            for (std::size_t j = 0; j < nPoints; ++j) {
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
    /// \param i  index of the basis function, i < nPoints (assumed, not checked)
    /// \return   a callable double(const double& x), in 1/(units of x). It keeps a pointer to
    ///           this basis.
    constexpr auto derivative(std::size_t i) const noexcept
    {
        return [this, i](const double& x) -> double {
            std::size_t j, k;

            double dL_i{0.0};
            double num{1.0};
            double den{1.0};

            for (j = 0; j < nPoints; ++j) {
                if (j != i) {
                    for (k = 0; k < nPoints; ++k) {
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
    /// \param xCoordinates  node coordinates x₀ … x_{nPoints−1}, pairwise distinct
    constexpr LagrangeBasis1D(const std::array<double, nPoints>& xCoordinates) noexcept
        : nodes_{xCoordinates} {};
    /// Basis with every node at 0, a placeholder that is replaced by assignment before use.
    constexpr LagrangeBasis1D() noexcept = default;
    /// Destructor, usable in constant expressions.
    constexpr ~LagrangeBasis1D() = default;
};

} // namespace fall_n::math

namespace fall_n::math {

/// One-dimensional Lagrange interpolant p(x) = Σᵢ fᵢ Lᵢ(x) of values fᵢ at nPoints nodes.
///
/// \tparam nPoints  number of nodes and nodal values
template <std::size_t nPoints>
class LagrangeInterpolator1D {

    using array_type = std::array<double, nPoints>;
    using Basis = fall_n::math::LagrangeBasis1D<nPoints>;

    Basis L{};            ///< Lagrange basis on the interpolation nodes
    array_type values_{}; ///< nodal values fᵢ, in the order of the nodes

public:
    /// Value p(x) = Σᵢ fᵢ Lᵢ(x) of the interpolant.
    ///
    /// \param x  evaluation coordinate, in the units of the nodes
    constexpr double operator()(double x) const noexcept
    {
        double value{0.0};
        for (std::size_t i = 0; i < nPoints; ++i)
            value += values_[i] * L[i](x);
        return value;
    };

    /// Derivative p′(x) = Σᵢ fᵢ Lᵢ′(x) of the interpolant.
    ///
    /// \param x  evaluation coordinate, in the units of the nodes
    constexpr double derivative(const double x) const noexcept
    {
        double value{0.0};
        for (std::size_t i = 0; i < nPoints; ++i)
            value += values_[i] * std::invoke(L.derivative(i), x);

        return value;
    };

    /// Interpolant through the points (xᵢ, yᵢ).
    ///
    /// \param xPoints_  node coordinates xᵢ, pairwise distinct
    /// \param yValues_  nodal values yᵢ
    constexpr LagrangeInterpolator1D(const array_type& xPoints_,
                                     const array_type& yValues_) noexcept
        : L{std::forward<const array_type&>(xPoints_)}, values_{yValues_} {};

    /// Interpolant of the nodal values yᵢ on a given basis.
    ///
    /// \param basis_    Lagrange basis on the nodes, copied
    /// \param yValues_  nodal values yᵢ
    constexpr LagrangeInterpolator1D(const Basis& basis_, const array_type& yValues_) noexcept
        : L{basis_}, values_{yValues_} {};

    /// Destructor, usable in constant expressions.
    constexpr ~LagrangeInterpolator1D() {};
};

// =================================================================================================
// =================================================================================================
// =================================================================================================

} // namespace fall_n::math

namespace fall_n::geom {

/// Tensor-product Lagrange basis on a grid of N₀ × N₁ × … × N_{d−1} nodes, d = sizeof...(Ni).
///
/// Each axis a carries a one-dimensional basis L⁽ᵃ⁾ on Nₐ nodes. The shape function with flat
/// index i is Nᵢ(x) = Πₐ L⁽ᵃ⁾_{iₐ}(xₐ), with the per-axis indices
/// (i₀, …, i_{d−1}) = fall_n::util::unflatten<Ni...>(i), in which i₀ varies fastest. The
/// constructor is consteval, so a basis is built in a constant expression, for example as
/// the static constexpr member of a Lagrangian cell. The callables returned by
/// shape_function() and shape_derivative() keep a pointer to this basis and must not
/// outlive it.
///
/// \tparam Ni  number of nodes along each axis, one value per spatial dimension
template <std::size_t... Ni>
class LagrangeBasis {

    /// First value N0 of the pack Ns, through partial specialization.
    template <std::size_t... Ns>
    struct First;

    template <std::size_t N0, std::size_t... Ns>
    struct First<N0, Ns...> : std::integral_constant<std::size_t, N0> {};

    static constexpr auto dim = sizeof...(Ni); ///< number of axes d

    /// Coordinates of n nodes along one axis.
    template <std::size_t n>
    using array_type = std::array<double, n>;
    /// One-dimensional Lagrange basis on n nodes.
    template <std::size_t n>
    using Basis = math::LagrangeBasis1D<n>;

    /// Type of nodes, one Array for d = 1 and a tuple of one Array per axis otherwise.
    using CoordinateType = std::
        conditional_t<dim == 1, array_type<First<Ni...>::value>, std::tuple<array_type<Ni>...>>;
    /// Type of axes, one LagrangeBasis1D for d = 1 and a tuple of one per axis otherwise.
    using BasisType =
        std::conditional_t<dim == 1, Basis<First<Ni...>::value>, std::tuple<Basis<Ni>...>>;

public:
    /// Node coordinates along each axis, as given to the constructor.
    ///
    /// For d = 1 this is the array of the N₀ node coordinates. Otherwise it is a tuple whose
    /// element a holds the Nₐ node coordinates of axis a.
    CoordinateType nodes{};
    /// One-dimensional Lagrange basis of each axis, built on nodes.
    ///
    /// For d = 1 this is a single LagrangeBasis1D. Otherwise it is a tuple whose element a is
    /// the `LagrangeBasis1D<Nₐ>` of axis a.
    BasisType axes{};

    /// Callable that evaluates the shape function Nᵢ(x) = Πₐ L⁽ᵃ⁾_{iₐ}(xₐ).
    ///
    /// \param i  flat node index, i < N₀ N₁ ⋯ N_{d−1}
    /// \return   a callable double(const R& x) for a range x with at least d coordinates,
    ///           read as x[0] … x[d−1]. It keeps a pointer to this basis.
    constexpr auto shape_function(std::size_t i) const noexcept
    {

        if constexpr (dim == 1) {
            return [this, i](const auto& x) -> double { return axes[i](x[0]); };
        } else {
            auto md_index = fall_n::util::unflatten<Ni...>(i);
            return [this, md_index](const std::ranges::range auto& x) -> double {
                return [&]<std::size_t... I>(std::index_sequence<I...>) -> double {
                    return (std::get<I>(axes)[md_index[I]](x[I]) * ...);
                }(std::make_index_sequence<dim>{});
            };
        }
    };

    /// Callable that evaluates the partial derivative ∂Nᵢ/∂x_j of a shape function.
    ///
    /// ∂Nᵢ/∂x_j = L⁽ʲ⁾′_{i_j}(x_j) Π_{a≠j} L⁽ᵃ⁾_{iₐ}(xₐ), the derivative of the axis-j factor
    /// times the values of the other factors. For d = 1, j is ignored.
    ///
    /// \param i  flat node index, i < N₀ N₁ ⋯ N_{d−1}
    /// \param j  coordinate direction of the derivative, j < d
    /// \return   a callable double(const R& x) for a range x with at least d coordinates. It
    ///           keeps a pointer to this basis.
    constexpr auto shape_derivative(std::size_t i, std::size_t j) const noexcept
    {
        if constexpr (dim == 1) {
            return [this, i](const std::ranges::range auto& x) -> double {
                return axes.derivative(i)(x[0]);
            };
        } else {
            auto md_index = fall_n::util::unflatten<Ni...>(i);

            return [this, md_index, j](const std::ranges::range auto& x) -> double {
                return [&]<std::size_t... I>(std::index_sequence<I...>) -> double {
                    return (((I != j)
                                 ? std::invoke(std::get<I>(axes)[md_index[I]], x[I])
                                 : std::invoke(std::get<I>(axes).derivative(md_index[I]), x[I])) *
                            ...);
                }(std::make_index_sequence<dim>{});
            };
        }
    };

    /// Interpolated value Σᵢ Fᵢ Nᵢ(X) of nodal values F at the point X.
    ///
    /// \param F  contiguous range of N₀ N₁ ⋯ N_{d−1} nodal values, in flat node order
    /// \param X  point with d coordinates
    /// \return   the interpolated value
    constexpr inline auto interpolate(const std::ranges::contiguous_range auto& F,
                                      const array_type<dim>& X) const noexcept
    {

        double value{0.0};

        if constexpr (dim == 1) {
            for (std::size_t i = 0; i < (Ni * ...); ++i)
                value += F[i] * axes[i](X[0]);
        } else {
            for (std::size_t i = 0; i < (Ni * ...); ++i) {
                auto md_index = fall_n::util::unflatten<Ni...>(i);

                value += [&]<std::size_t... I>(const auto& x,
                                               std::index_sequence<I...>) { // Templated Lambda
                    return (F[i] * (std::get<I>(axes)[md_index[I]](x[I]) * ...)); // Fold expression
                }(X, std::make_index_sequence<dim>{});
            };
        }
        return value;
    };

    /// Derivative ∂/∂X_j of the interpolant Σᵢ Fᵢ Nᵢ(X) at the point X.
    ///
    /// With Nᵢ(X) = Π_k L_{a_k}(X_k), where (a_0, …, a_{d−1}) is the multi-index of node i,
    ///
    ///     ∂/∂X_j Σᵢ Fᵢ Nᵢ(X) = Σᵢ Fᵢ L'_{a_j}(X_j) Π_{k≠j} L_{a_k}(X_k).
    ///
    /// \param F  contiguous range of nodal values, in flat node order (first index fastest)
    /// \param X  point with d coordinates
    /// \param j  coordinate direction of the derivative, j < d (assumed, not checked)
    /// \return   the derivative of the interpolant along X_j
    constexpr inline auto interpolate_derivative(const std::ranges::contiguous_range auto& F,
                                                 const array_type<dim>& X,
                                                 [[maybe_unused]] std::size_t j) const noexcept
    {
        double value{0.0};
        if constexpr (dim == 1) {
            for (std::size_t i = 0; i < (Ni * ...); ++i)
                value += F[i] * axes.derivative(i)(X[0]);
        } else {
            for (std::size_t i = 0; i < (Ni * ...); ++i) {
                auto md_index = fall_n::util::unflatten<Ni...>(i);
                value += F[i] * [&]<std::size_t... I>(std::index_sequence<I...>) -> double {
                    return ((I != j ? std::get<I>(axes)[md_index[I]](X[I])
                                    : std::get<I>(axes).derivative(md_index[I])(X[I])) *
                            ...);
                }(std::make_index_sequence<dim>{});
            }
        }
        return value;
    };

    /// Basis on the given node coordinates of each axis, built at compile time (consteval).
    ///
    /// \param xCoordinates  one array per axis a with its Nₐ node coordinates, pairwise distinct
    consteval LagrangeBasis(const array_type<Ni>&... xCoordinates) noexcept
        : nodes{xCoordinates...}, axes{Basis<Ni>{xCoordinates}...} {};

    /// Destructor, usable in constant expressions.
    constexpr ~LagrangeBasis() = default;
};

} // namespace fall_n::geom

namespace fall_n::geom {

/// Tensor-product Lagrange interpolant Σᵢ fᵢ Nᵢ(X) of nodal values on a regular grid.
///
/// It pairs a geom::LagrangeBasis with the nodal values fᵢ and evaluates the sum with
/// LagrangeBasis::interpolate. Both are built at compile time (consteval constructors).
///
/// \tparam Ni  number of nodes along each axis, one value per spatial dimension
template <std::size_t... Ni>
class LagrangeInterpolator {

    template <std::size_t n>
    using array_type = std::array<double, n>;

    template <std::size_t... n>
    using Basis = fall_n::geom::LagrangeBasis<n...>;

    static constexpr std::size_t dim = sizeof...(Ni);

public:
    Basis<Ni...> basis{};             ///< tensor-product basis on the grid nodes
    array_type<(Ni * ...)> fValues{}; ///< nodal values fᵢ, in flat node order

    /// Interpolated value Σᵢ fᵢ Nᵢ(X) at the point X.
    ///
    /// \param X  point with d coordinates
    /// \return   the interpolant at X
    constexpr double operator()(const array_type<dim>& X) const noexcept
    {
        return basis.interpolate(fValues, X);
    };

    /// Interpolant of the nodal values fi_ on basis_, built at compile time (consteval).
    ///
    /// \param basis_  tensor-product basis on the grid nodes, copied
    /// \param fi_     nodal values, in flat node order
    consteval LagrangeInterpolator(const Basis<Ni...>& basis_, array_type<(Ni * ...)> fi_)
        : basis{basis_}, fValues{fi_} {};

    /// Destructor, usable in constant expressions.
    constexpr ~LagrangeInterpolator() = default;
};

} // namespace fall_n::geom
