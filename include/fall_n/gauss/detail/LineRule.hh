// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// One-dimensional quadrature rule on [−1, 1] built from a node and weight table,
/// detail::LineRule.
///
/// gauss::Lobatto and gauss::Radau are aliases of detail::LineRule with the table adapters
/// detail::LobattoTable and detail::RadauTable.

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include <Eigen/Dense>

namespace fall_n::gauss::detail {

/// One-dimensional quadrature rule built from the node and weight tables of a provider.
///
/// The rule stores the n nodes of the provider as one-coordinate points, keeps the provider's
/// order and models gauss::Rule. All data is static and built at compile time. The weights
/// exclude any element Jacobian.
///
/// \tparam RuleProvider  table source with the static member templates
///                       `template <std::size_t n> points()` and `weights()`, each returning
///                       n values usable in a constant expression. detail::LobattoTable and
///                       detail::RadauTable provide them. Not constrained by a concept, so a
///                       provider without these members fails to compile.
/// \tparam n             number of points, at least 1 (checked at compile time). The provider's
///                       tables check the upper end of its range at compile time.
template <typename RuleProvider, std::size_t n>
class LineRule {
    static_assert(n > 0, "A Gauss-Lobatto or Gauss-Radau rule needs at least one point");

    using LocalCoordView = std::span<const double>; ///< View of the coordinate of one point.
    using NaturalArray = std::array<double, 1>;     ///< Stored coordinate of one point.
    using PointArray = std::array<NaturalArray, n>; ///< Stored coordinates of all points.

    static constexpr auto nodes_ = RuleProvider::template points<n>();    ///< Nodes ξ_i.
    static constexpr auto weights_ = RuleProvider::template weights<n>(); ///< Weights w_i.

    /// Copies each node of nodes_ into a one-coordinate point.
    static consteval PointArray make_points() noexcept
    {
        PointArray points{};
        for (std::size_t i = 0; i < n; ++i) {
            points[i][0] = nodes_[i];
        }
        return points;
    }

    /// Nodes as one-coordinate points, the storage that xi views.
    static constexpr PointArray points_ = make_points();

public:
    static constexpr std::size_t num_points = n; ///< Number of points n.

    /// Reference coordinate ξ_i of point i, as a view of one entry.
    ///
    /// \param i  point index, in the order of the provider's table
    /// \pre   i < n (assumed, not checked)
    /// \return a view into static storage, valid for the whole program
    static constexpr auto xi(std::size_t i) noexcept
    {
        const auto& point = points_[i];
        return LocalCoordView{point.data(), point.size()};
    }

    /// Weight w_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < n (assumed, not checked)
    static constexpr auto weight(std::size_t i) noexcept { return weights_[i]; }

    /// Applies the rule to f and returns Σ_i w_i f(ξ_i), without any element Jacobian.
    ///
    /// f is called once per point with a one-entry view of ξ_i. If the return type R of f is
    /// an Eigen dense type (derived from Eigen::MatrixBase<R>), each value is evaluated and
    /// the sum is an Eigen::Matrix<double> with the compile-time sizes of R. Otherwise the sum
    /// has type R, starts from the value-initialized R{} and adds w_i f(ξ_i) with +=, so R{}
    /// must be the zero of R, as it is for arithmetic types.
    ///
    /// \param f  integrand, invocable with a std::span<const double>; one that returns void
    ///           fails a static_assert
    /// \pre   f does not throw (assumed). The operator is noexcept.
    /// \return the weighted sum over the n points
    constexpr decltype(auto) operator()(std::invocable<LocalCoordView> auto&& f) const noexcept
    {
        using ReturnType = std::invoke_result_t<decltype(f), LocalCoordView>;

        static_assert(!std::is_void_v<ReturnType>,
                      "Quadrature requires a callable that returns a value.");

        if constexpr (std::is_base_of_v<Eigen::MatrixBase<ReturnType>, ReturnType>) {
            using MatrixType =
                Eigen::Matrix<double, ReturnType::RowsAtCompileTime, ReturnType::ColsAtCompileTime>;
            return [&]<std::size_t... I>(std::index_sequence<I...>) -> MatrixType {
                return ((f(xi(I)).eval() * weights_[I]) + ...);
            }(std::make_index_sequence<n>{});
        } else {
            ReturnType value{};
            for (std::size_t i = 0; i < n; ++i) {
                value += weights_[i] * f(xi(i));
            }
            return value;
        }
    }

    /// Creates the rule. It has no per-object state, all data is static.
    constexpr LineRule() noexcept = default;
    /// Destroys the rule. It owns no resources.
    constexpr ~LineRule() noexcept = default;
};

} // namespace fall_n::gauss::detail
