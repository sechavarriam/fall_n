// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Gauss–Lobatto rule on [−1, 1]^d, gauss::Lobatto, and its table adapter.
///
/// detail::LobattoTable hands the tables of detail/lobatto.hh to detail::TensorRule, and
/// gauss::Lobatto<n...> names the resulting rule.

#include <fall_n/gauss/detail/lobatto.hh>
#include <fall_n/gauss/detail/TensorRule.hh>

namespace fall_n::gauss {

namespace detail {

/// Source of the Gauss–Lobatto nodes and weights for detail::TensorRule.
struct LobattoTable {
    /// Nodes of the n-point Gauss–Lobatto rule on [−1, 1], ascending.
    ///
    /// \tparam n  number of points, 1..10, checked at compile time by lobatto_points
    /// \return lobatto_points<n>()
    template <std::size_t n>
    static consteval auto points()
    {
        return lobatto_points<n>();
    }

    /// Weights of the n-point Gauss–Lobatto rule, in the order of points<n>().
    ///
    /// \tparam n  number of points, 1..10, checked at compile time by lobatto_weights
    /// \return lobatto_weights<n>()
    template <std::size_t n>
    static consteval auto weights()
    {
        return lobatto_weights<n>();
    }
};

} // namespace detail

/// Tensor-product Gauss–Lobatto rule on [−1, 1]^d with n_k points on axis k.
///
/// Along an axis with n ≥ 2 points the points include both end points, −1 first and +1 last in
/// an ascending list, and the rule integrates exactly every polynomial of degree at most 2n − 3
/// in that coordinate. For n = 1 the table holds the midpoint rule (node 0, weight 2), exact to
/// degree 1, because one point cannot hold both end points. Point i has the axis indices
/// (i_0, …, i_{d−1}) with the first axis fastest, and its weight is the product of the weights of
/// its axes. The weights sum to 2^d and exclude any element Jacobian. The rule models
/// gauss::Rule. Lobatto<n> is the line rule, and Lobatto<n...> on a mesh::Spectral cell with the
/// same counts has its points at the nodes of the cell.
///
/// \tparam n  number of points along each axis, one value per axis, each in 1..10, checked at
///            compile time by the node and weight tables
template <std::size_t... n>
using Lobatto = detail::TensorRule<detail::LobattoTable, n...>;

} // namespace fall_n::gauss
