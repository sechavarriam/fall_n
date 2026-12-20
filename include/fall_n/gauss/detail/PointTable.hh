// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Point and weight storage with the weighted sum Σ_i w_i f(x_i), detail::PointTable.
///
/// detail::PointTable is the base class of detail::CellRule. The aliases
/// gauss::PointStorage and gauss::WeightStorage give its default storage.

#include <array>
#include <concepts>
#include <iostream>
#include <functional>
#include <algorithm>
#include <numeric>
#include <type_traits>
#include <utility>

#include <tuple>

#include <Eigen/Dense>

// Clang builds also include <format> and <print>.
#ifdef __clang__
#include <format>
#include <print>
#endif

#include <fall_n/gauss/detail/legendre.hh>

#include <fall_n/util/index.hh>

namespace fall_n::gauss {

/// Default weight storage of detail::PointTable, one double per point.
///
/// \tparam nPoints  number of points
template <std::size_t nPoints>
using WeightStorage = std::array<double, nPoints>;

/// Default point storage of detail::PointTable, one double per point.
///
/// It suits one-dimensional rules. detail::CellRule replaces it with an array of coordinate
/// arrays.
///
/// \tparam nPoints  number of points
template <std::size_t nPoints>
using PointStorage = std::array<double, nPoints>;

} // namespace fall_n::gauss

namespace fall_n::gauss::detail {

/// Storage of the points and weights of a quadrature rule, with the sum Σ_i w_i f(x_i).
///
/// PointTable holds no rule of its own. A derived class fills points and weights, as the
/// consteval constructor of detail::CellRule does. The sum runs over the points in storage
/// order and includes no element Jacobian.
///
/// \tparam nPoints  number of points, at least 1 (assumed, not checked)
/// \tparam P        point container indexed by point; PointStorage<nPoints> unless
///                  given
/// \tparam W        weight container indexed by point; WeightStorage<nPoints> unless
///                  given
template <std::size_t nPoints,
          typename P = PointStorage<nPoints>,
          typename W = WeightStorage<nPoints>>
class PointTable {
public:
    P points;  ///< Points x_i, in the order the derived rule fills them.
    W weights; ///< Weights w_i, one per point, in the order of points.

    /// Weighted sum Σ_i w_i f(x_i) over all nPoints points.
    ///
    /// The type of the sum depends on the return type R of f:
    /// - double: std::inner_product accumulates the terms from 0.0;
    /// - an Eigen dense type (derived from Eigen::MatrixBase<R>): the sum is an
    ///   Eigen::Matrix<double> with the compile-time sizes of R;
    /// - any other type: the sum has type R, starts from f(x_0) w_0 and adds the other terms
    ///   with +=.
    ///
    /// A callable that returns void fails a static_assert.
    ///
    /// \tparam F            integrand type, invocable with one point
    /// \param  function2eval  integrand f
    /// \pre    f does not throw (assumed). The operator is noexcept.
    /// \return the weighted sum
    template <std::invocable<decltype(points[0])> F>
    constexpr decltype(auto) operator()(F&& function2eval) const noexcept
    {
        using Value = std::invoke_result_t<F, decltype(points[0])>;

        static_assert(!std::is_same_v<Value, void>,
                      "Quadrature requires a callable that returns a value.");

        if constexpr (std::is_same_v<Value, double>) {
            return std::inner_product(
                weights.begin(), weights.end(), points.begin(), double(0.0), std::plus<>(),
                [&](const auto& w, const auto& x) { return w * function2eval(x); });
        } else if constexpr (std::is_base_of_v<Eigen::MatrixBase<Value>, Value>) // Eigen
        {
            using MatrixType =
                Eigen::Matrix<double, Value::RowsAtCompileTime, Value::ColsAtCompileTime>;
            return [&]<std::size_t... I>(std::index_sequence<I...>) -> MatrixType {
                return ((function2eval(points[I]) * weights[I]) + ...);
            }(std::make_index_sequence<nPoints>{});
        } else //default
        {
            Value result = function2eval(points[0]) * weights[0];
            for (std::size_t i = 1; i < nPoints; ++i) {
                result += function2eval(points[i]) * weights[i];
            }
            return result;
        }
    }

    /// Leaves points and weights uninitialized for the derived class to fill.
    constexpr PointTable() {};
    /// Destroys the table. It owns no resources.
    constexpr ~PointTable() {};
};

} // namespace fall_n::gauss::detail
