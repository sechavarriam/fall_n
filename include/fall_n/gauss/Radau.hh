// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Gauss–Radau line rule on [−1, 1] with one end point, gauss::Radau, and its table adapter.
///
/// detail::RadauTable hands the tables of detail/radau.hh for one end point to
/// detail::TensorRule, and gauss::Radau<n, endpoint> names the resulting rule.

#include <fall_n/gauss/detail/radau.hh>
#include <fall_n/gauss/detail/TensorRule.hh>

namespace fall_n::gauss {

namespace detail {

/// Source of the Gauss–Radau nodes and weights with a given end point for detail::TensorRule.
///
/// \tparam endpoint  end point of [−1, 1] that belongs to the rule
template <Endpoint endpoint>
struct RadauTable {
    /// Nodes of the n-point Gauss–Radau rule on [−1, 1] with the given end point, ascending.
    ///
    /// \tparam n  number of points, 1..10, checked at compile time by radau_points
    /// \return radau_points<n, endpoint>()
    template <std::size_t n>
    static consteval auto points()
    {
        return radau_points<n, endpoint>();
    }

    /// Weights of the n-point Gauss–Radau rule, in the order of points<n>().
    ///
    /// \tparam n  number of points, 1..10, checked at compile time by radau_weights
    /// \return radau_weights<n, endpoint>()
    template <std::size_t n>
    static consteval auto weights()
    {
        return radau_weights<n, endpoint>();
    }
};

} // namespace detail

/// Gauss–Radau rule with n points on the reference segment [−1, 1] and one end point.
///
/// With Endpoint::left the first point is −1. With Endpoint::right the last point is +1, and
/// the rule is the mirror image ξ ↦ −ξ of the left rule. The points are ascending. For n ≥ 2
/// the rule integrates exactly every polynomial of degree at most 2n − 2. For n = 1 the table
/// holds the midpoint rule (node 0, weight 2), exact to degree 1, which contains no end point.
/// The weights sum to 2 and exclude any element Jacobian. The rule is one-dimensional and
/// models gauss::Rule.
///
/// \tparam n         number of points, 1..10, checked at compile time by the tables
/// \tparam endpoint  end point that belongs to the rule, Endpoint::left by default
template <std::size_t n, Endpoint endpoint = Endpoint::left>
using Radau = detail::TensorRule<detail::RadauTable<endpoint>, n>;

} // namespace fall_n::gauss
