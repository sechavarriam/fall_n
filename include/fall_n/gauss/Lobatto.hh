// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Gauss–Lobatto line rule on [−1, 1], gauss::Lobatto, and its table adapter.
///
/// detail::LobattoTable hands the tables of detail/lobatto.hh to detail::LineRule, and
/// gauss::Lobatto<n> names the resulting rule.

#include <fall_n/gauss/detail/lobatto.hh>
#include <fall_n/gauss/detail/LineRule.hh>

namespace fall_n::gauss {

namespace detail {

/// Source of the Gauss–Lobatto nodes and weights for detail::LineRule.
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

/// Gauss–Lobatto rule with n points on the reference segment [−1, 1].
///
/// For n ≥ 2 the points include both end points, −1 first and +1 last in an ascending list,
/// and the rule integrates exactly every polynomial of degree at most 2n − 3. For n = 1 the
/// table holds the midpoint rule (node 0, weight 2), exact to degree 1, because one point
/// cannot hold both end points. The weights sum to 2 and exclude any element Jacobian. The
/// rule is one-dimensional and models gauss::Rule.
///
/// \tparam n  number of points, 1..10, checked at compile time by the node and weight tables
template <std::size_t n>
using Lobatto = detail::LineRule<detail::LobattoTable, n>;

} // namespace fall_n::gauss
