// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Reads of one point that a set of points may offer beyond mat::MaterialPoints, with the answer
/// of a set that does not offer them. A layer over any set of points and the erased block ask
/// through these functions.

#include <cstddef>

#include <fall_n/mat/FieldSnapshot.hh>

namespace fall_n::mat::detail {

/// Tangent D₀ of the virgin material of point i. A set without a tangent per point has one
/// material, so it gives that of the set.
template <class Points>
[[nodiscard]] auto point_initial_tangent(const Points& points, [[maybe_unused]] std::size_t i)
{
    if constexpr (requires { points.initial_tangent(i); }) {
        return points.initial_tangent(i);
    } else {
        return points.initial_tangent();
    }
}

/// The named record of the fields of point i, empty for a set that does not fill one.
template <class Points>
[[nodiscard]] FieldSnapshot point_named_fields([[maybe_unused]] const Points& points,
                                               [[maybe_unused]] std::size_t i)
{
    if constexpr (requires { points.named_fields(i); }) {
        return points.named_fields(i);
    } else {
        return {};
    }
}

/// Whether point i takes internal variables through set_variables. A set that does not say
/// takes them where it shows some.
template <class Points>
[[nodiscard]] bool point_takes_variables(const Points& points, std::size_t i)
{
    if constexpr (requires { points.takes_variables(i); }) {
        return points.takes_variables(i);
    } else {
        return static_cast<bool>(points.variables_ref(i));
    }
}

} // namespace fall_n::mat::detail
