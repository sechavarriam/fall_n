// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Fixed quadrature rule of a simplex element of order 1 or 2, gauss::SimplexRule.
///
/// gauss::SimplexRule<TopDim, Order> wraps the table that detail::default_simplex selects
/// from detail/simplex.hh and models gauss::Rule on the unit simplex.

#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include <Eigen/Dense>

#include <fall_n/gauss/detail/simplex.hh>

namespace fall_n::gauss {

/// Fixed quadrature rule on the unit simplex for a simplex element of a given order.
///
/// The reference cell is S_D = {ξ : ξ_k ≥ 0, ξ_1 + ⋯ + ξ_D ≤ 1} with D = TopDim, and the
/// weights sum to its measure 1/D!. detail::default_simplex chooses the table:
///
/// | TopDim | Order | Points | Exact degree | Rule                            |
/// |--------|-------|--------|--------------|---------------------------------|
/// | 1      | 1     | 1      | 1            | midpoint of [0, 1]              |
/// | 1      | 2     | 2      | 3            | Gauss–Legendre mapped to [0, 1] |
/// | 2      | 1     | 3      | 2            | three interior points           |
/// | 2      | 2     | 7      | 5            | Dunavant                        |
/// | 3      | 1     | 4      | 2            | Hammer–Marlowe–Stroud           |
/// | 3      | 2     | 4      | 2            | Hammer–Marlowe–Stroud           |
///
/// All these weights are positive and exclude any element Jacobian. The points are in the
/// order of the factory in detail/simplex.hh. All data is built at compile time.
///
/// \tparam TopDim  dimension of the simplex, 1..3
/// \tparam Order   polynomial order of the element, 1 or 2. Other pairs do not compile.
template <std::size_t TopDim, std::size_t Order>
class SimplexRule {
    /// Table type that detail::default_simplex<TopDim, Order>() returns.
    using rule_type = decltype(detail::default_simplex<TopDim, Order>());
    /// View of the reference coordinates ξ of one point, TopDim entries.
    using LocalCoordView = std::span<const double>;

    /// The selected table, built once at compile time.
    static constexpr rule_type rule_ = detail::default_simplex<TopDim, Order>();

public:
    /// Number of points of the selected table.
    static constexpr std::size_t num_points = rule_type::num_points;

    /// Reference coordinates ξ_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    /// \return a view of TopDim coordinates into static storage, valid for the whole program
    static constexpr auto xi(std::size_t i) noexcept
    {
        const auto& p = rule_.xi(i);
        return LocalCoordView{p.data(), p.size()};
    }

    /// Weight w_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    static constexpr double weight(std::size_t i) noexcept { return rule_.weight(i); }

    /// Applies the rule to f and returns Σ_i w_i f(ξ_i), without any element Jacobian.
    ///
    /// For an arithmetic return type of f the terms are accumulated in a double from 0.0 and
    /// the result is a double. For an Eigen expression the sum starts from the evaluated
    /// first term, so the result is a plain matrix of the same size. Any other return type
    /// (std::complex, for example) starts from the first term and must support `*` by a
    /// double and `+=`.
    ///
    /// \param f  integrand, invocable with a std::span<const double>
    /// \pre   f does not throw (assumed). The operator is noexcept.
    /// \return the weighted sum over all num_points points
    constexpr decltype(auto) operator()(std::invocable<LocalCoordView> auto&& f) const noexcept
    {
        using ReturnType = std::invoke_result_t<decltype(f), LocalCoordView>;

        if constexpr (std::is_arithmetic_v<std::decay_t<ReturnType>>) {
            double result = 0.0;
            for (std::size_t i = 0; i < num_points; ++i) {
                const auto& pt = rule_.xi(i);
                const LocalCoordView xv{pt.data(), pt.size()};
                result += rule_.weight(i) * f(xv);
            }
            return result;
        } else if constexpr (std::is_base_of_v<Eigen::MatrixBase<ReturnType>, ReturnType>) {
            const auto& pt0 = rule_.xi(0);
            const LocalCoordView xv0{pt0.data(), pt0.size()};
            auto result = (f(xv0) * rule_.weight(0)).eval();
            for (std::size_t i = 1; i < num_points; ++i) {
                const auto& pt = rule_.xi(i);
                const LocalCoordView xv{pt.data(), pt.size()};
                result += f(xv) * rule_.weight(i);
            }
            return result;
        } else {
            const auto& pt0 = rule_.xi(0);
            const LocalCoordView xv0{pt0.data(), pt0.size()};
            auto result = f(xv0) * rule_.weight(0);
            for (std::size_t i = 1; i < num_points; ++i) {
                const auto& pt = rule_.xi(i);
                const LocalCoordView xv{pt.data(), pt.size()};
                result += f(xv) * rule_.weight(i);
            }
            return result;
        }
    }

    /// Creates the rule. It has no per-object state, all data is static.
    constexpr SimplexRule() noexcept = default;
    /// Destroys the rule. It owns no resources.
    constexpr ~SimplexRule() noexcept = default;
};

} // namespace fall_n::gauss
