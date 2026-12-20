// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Selection of a line rule on [−1, 1] by family and number of points.
///
/// gauss::Family names the Gauss–Legendre, Gauss–Lobatto and Gauss–Radau families, with a
/// label table for text output. gauss::FamilyRule maps a family and a point count to the rule
/// type, and gauss::FamilyTraits gives the end points and the exact degree of that rule.

#include <array>
#include <cstddef>
#include <string_view>

#include <fall_n/util/Label.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/gauss/Radau.hh>

namespace fall_n::gauss {

/// Family of a quadrature rule on the reference segment [−1, 1].
///
/// Callers use it to choose a line rule, for example along a beam axis, as a template argument
/// of FamilyRule or as a run-time value. The exact degrees quoted below hold for n ≥ 2 points.
/// With one point every family holds the midpoint rule, exact to degree 1 and without end
/// points.
enum class Family {
    legendre,   ///< Gauss–Legendre, interior points only, exact to degree 2n − 1.
    lobatto,    ///< Gauss–Lobatto, with both end points −1 and +1, exact to degree 2n − 3.
    radau_left, ///< Gauss–Radau with the end point −1, exact to degree 2n − 2.
    radau_right ///< Gauss–Radau with the end point +1, exact to degree 2n − 2.
};

/// Label table of Family, found by argument-dependent lookup.
///
/// Each enumerator is labeled with its own name. util::to_string and util::from_string read
/// this table, and the static_assert below checks it with util::is_complete.
///
/// \return one (enumerator, label) pair per enumerator, in enumerator order
[[nodiscard]] constexpr std::array<fall_n::util::Label<Family>, 4> labels(Family) noexcept
{
    using enum Family;
    return {{{legendre, "legendre"},
             {lobatto, "lobatto"},
             {radau_left, "radau_left"},
             {radau_right, "radau_right"}}};
}
static_assert(fall_n::util::is_complete(labels(Family{})));

} // namespace fall_n::gauss

namespace fall_n::gauss::detail {

/// Maps a family and a number of points to the rule type, in the member `type`.
///
/// The primary template is declared but not defined, so a family without a specialization
/// fails to compile. FamilyRule is the public interface.
///
/// \tparam family  rule family
/// \tparam n       number of points
template <Family family, std::size_t n>
struct RuleFor;

/// Gauss–Legendre family: the rule is Legendre<n>.
template <std::size_t n>
struct RuleFor<Family::legendre, n> {
    using type = Legendre<n>; ///< One-dimensional Gauss–Legendre rule with n points.
};

/// Gauss–Lobatto family: the rule is Lobatto<n>.
template <std::size_t n>
struct RuleFor<Family::lobatto, n> {
    using type = Lobatto<n>; ///< Gauss–Lobatto rule with n points.
};

/// Gauss–Radau family with the end point −1: the rule is Radau<n, Endpoint::left>.
template <std::size_t n>
struct RuleFor<Family::radau_left, n> {
    using type = Radau<n, Endpoint::left>; ///< Gauss–Radau rule with n points and the node −1.
};

/// Gauss–Radau family with the end point +1: the rule is Radau<n, Endpoint::right>.
template <std::size_t n>
struct RuleFor<Family::radau_right, n> {
    using type = Radau<n, Endpoint::right>; ///< Gauss–Radau rule with n points and the node +1.
};

} // namespace fall_n::gauss::detail

namespace fall_n::gauss {

/// Rule type of a family with n points on [−1, 1]: Legendre<n>, Lobatto<n> or Radau<n, e>.
///
/// Every result models gauss::Rule. FamilyTraits<family, n> describes the same rule.
///
/// \tparam family  rule family
/// \tparam n       number of points, 1..20 for Family::legendre and 1..10 for the others. The
///                 node and weight tables check the range at compile time when the rule is
///                 instantiated.
template <Family family, std::size_t n>
using FamilyRule = typename detail::RuleFor<family, n>::type;

/// Compile-time properties of the rule FamilyRule<family, n>: end points and exact degree.
///
/// The values follow the tables of the rule, including the one-point case, where every family
/// holds the midpoint rule. FamilyTraits itself checks neither n nor the table range.
///
/// \tparam family  rule family
/// \tparam n       number of points, at least 1 (assumed, not checked)
template <Family family, std::size_t n>
struct FamilyTraits {
    static constexpr std::size_t num_points = n; ///< Number of points n.
    /// True when ξ = −1 is a point of the rule: Family::lobatto or Family::radau_left with
    /// n ≥ 2.
    static constexpr bool has_left_end =
        (family == Family::lobatto || family == Family::radau_left) && (n >= 2);
    /// True when ξ = +1 is a point of the rule: Family::lobatto or Family::radau_right with
    /// n ≥ 2.
    static constexpr bool has_right_end =
        (family == Family::lobatto || family == Family::radau_right) && (n >= 2);
    /// Highest degree p such that the rule integrates every polynomial of degree at most p
    /// exactly.
    ///
    /// p = 1 for n = 1 (the midpoint rule), and for n ≥ 2 p = 2n − 1 for Gauss–Legendre,
    /// 2n − 3 for Gauss–Lobatto and 2n − 2 for both Gauss–Radau families. The rule misses at
    /// degree p + 1.
    static constexpr int exact_degree = []() constexpr {
        if constexpr (n == 1) {
            return 1;
        } else if constexpr (family == Family::legendre) {
            return static_cast<int>(2 * n - 1);
        } else if constexpr (family == Family::lobatto) {
            return static_cast<int>(2 * n - 3);
        } else {
            return static_cast<int>(2 * n - 2);
        }
    }();
};

} // namespace fall_n::gauss
