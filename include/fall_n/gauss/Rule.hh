// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The gauss::Rule concept, the interface that every quadrature rule of fall_n provides.
///
/// A rule integrates over its reference cell as Σ_i w_i f(ξ_i). Its weights exclude the
/// Jacobian determinant of an element map, because the element applies its own differential
/// measure. The weights therefore sum to the measure of the reference cell.

#include <concepts>
#include <cstddef>
#include <span>

namespace fall_n::gauss {

/// Quadrature rule on a reference cell whose points and weights are read through the type.
///
/// A type Q models Rule when these expressions are valid for a `std::size_t i`:
/// - `Q::num_points`, the number of points, convertible to `std::size_t`. Every model declares
///   it `static constexpr`, and the holder of mesh::Cell reads it as a constant expression.
/// - `Q::xi(i)`, the reference coordinates ξ_i of point i, convertible to
///   `std::span<const double>` with one entry per reference axis.
/// - `Q::weight(i)`, the weight w_i of point i, convertible to `double`.
///
/// Both calls name the type and not an object, so every model declares xi and weight as
/// static member functions.
///
/// The concept checks only these expressions. It does not check the index range
/// 0 ≤ i < num_points, the length of the span or the sum of the weights. Every model in this
/// namespace keeps the invariant that its weights exclude the element Jacobian and sum to the
/// measure of the reference cell: 2^d on [−1, 1]^d (Legendre, Lobatto, Radau) and 1/D! on the
/// unit D-simplex (SimplexRule, ConicalProduct).
///
/// The holder of mesh::Cell constrains its integration strategy with this concept. It reads num_points
/// to size the integration points of an element and calls xi and weight to place and weigh
/// them. The concept does not require the call operator that the models also provide.
///
/// \tparam Q  candidate rule type
template <typename Q>
concept Rule = requires(std::size_t i) {
    { Q::num_points } -> std::convertible_to<std::size_t>;
    { Q::xi(i) } -> std::convertible_to<std::span<const double>>;
    { Q::weight(i) } -> std::convertible_to<double>;
};

} // namespace fall_n::gauss
