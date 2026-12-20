// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Compile-time table of the tensor-product Gauss–Legendre rule on [−1, 1]^d, detail::CellRule.
///
/// detail::CellRule<n...> combines the one-dimensional tables of detail/legendre.hh axis by
/// axis and stores the result in a detail::PointTable. gauss::Legendre is its public wrapper.

#include <array>
#include <tuple>

#include <fall_n/gauss/detail/PointTable.hh>

namespace fall_n::gauss::detail {

/// Compile-time table of the tensor-product Gauss–Legendre rule with n_k points on axis k.
///
/// The consteval constructor fills the points and weights of the PointTable base. Point i has
/// the axis indices (i_0, …, i_{d−1}) = util::unflatten<n...>(i), that is
/// i = i_0 + n_0 (i_1 + n_1 (i_2 + ⋯)), so the first axis runs fastest. Its coordinates are the
/// one-dimensional nodes ξ_{i_k} of each axis and its weight is the product
/// w_{i_0} w_{i_1} ⋯ w_{i_{d−1}} of the one-dimensional weights. The rule integrates exactly
/// every polynomial whose degree in coordinate k is at most 2 n_k − 1.
///
/// \tparam n  number of points along each axis, one value per dimension. Each value must lie
///            in 1..20, which legendre_points and legendre_weights check at compile time.
template <std::size_t... n>
class CellRule
    : public PointTable<(n * ...), std::array<std::array<double, sizeof...(n)>, (n * ...)>> {
    static_assert(((n > 0) && ...), "A Gauss-Legendre rule needs at least one point on every axis");

    static constexpr std::size_t dim{sizeof...(n)}; ///< Number of axes d.

public:
    static constexpr std::size_t num_points{(n * ...)}; ///< Number of points, the product of n.

    using point_type = std::array<double, dim>;            ///< Reference coordinates of one point.
    using PointArray = std::array<point_type, num_points>; ///< Coordinates of all points, in order.

    /// Base class that stores the points and weights and forms the weighted sum.
    using Quadr = PointTable<num_points, PointArray>;
    /// Weighted sum Σ_i w_i f(ξ_i) over all points, inherited from PointTable.
    using Quadr::operator();

    /// One-dimensional Gauss–Legendre nodes of each axis, legendre_points<n_k>() for axis k.
    static constexpr std::tuple<std::array<double, n>...> axis_points{legendre_points<n>()...};
    /// One-dimensional Gauss–Legendre weights of each axis, legendre_weights<n_k>() for axis k.
    static constexpr std::tuple<std::array<double, n>...> axis_weights{legendre_weights<n>()...};

    /// Sets the weight of every point to the product of the axis weights of its indices.
    ///
    /// The constructor calls it.
    constexpr void fill_weights() noexcept
    {
        for (std::size_t i = 0; i < num_points; ++i) {
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                Quadr::weights[i] =
                    (std::get<Is>(axis_weights)[fall_n::util::unflatten<n...>(i)[Is]] * ...);
            }(std::make_index_sequence<dim>{});
        };
    };

    /// Sets the coordinates of every point to the axis nodes of its indices.
    ///
    /// The constructor calls it.
    constexpr void fill_points() noexcept
    {
        for (std::size_t i = 0; i < num_points; ++i) {
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                Quadr::points[i] =
                    std::array{std::get<Is>(axis_points)[fall_n::util::unflatten<n...>(i)[Is]]...};
            }(std::make_index_sequence<dim>{});
        };
    };

public:
    /// Reference coordinates ξ_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    /// \return a reference into this object, valid while the object lives. gauss::Legendre keeps
    ///         its table in a static constexpr object, so there the reference never dangles.
    constexpr const point_type& xi(std::size_t i) const noexcept { return Quadr::points[i]; };

    /// Weight w_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    constexpr double weight(std::size_t i) const noexcept { return Quadr::weights[i]; };

    /// Builds the table at compile time with fill_weights and fill_points.
    consteval CellRule()
    {
        fill_weights();
        fill_points();
    };

    /// Destroys the table. It owns no resources.
    constexpr ~CellRule() = default;
};

}
