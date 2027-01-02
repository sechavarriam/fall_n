// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Tensor-product rule on [−1, 1]^d built from the node and weight tables of a provider,
/// detail::TensorRule.
///
/// gauss::Lobatto and gauss::Radau are aliases of detail::TensorRule with the table adapters
/// detail::LobattoTable and detail::RadauTable. A line rule is the rule of one axis.

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include <Eigen/Dense>

#include <fall_n/util/index.hh>

namespace fall_n::gauss::detail {

/// Tensor-product quadrature rule with n_k points of one family of line rules on axis k.
///
/// Point i has the axis indices (i_0, …, i_{d−1}) with i = i_0 + n_0 (i_1 + n_1 (i_2 + ⋯)), so
/// the first axis runs fastest. Its coordinates are the nodes of the provider for those
/// indices, in the order of the provider, and its weight is the product of their weights. The
/// rule models gauss::Rule. All data is static and built at compile time. The weights exclude
/// any element Jacobian.
///
/// \tparam RuleProvider  table source with the static member templates
///                       `template <std::size_t n> points()` and `weights()`, each returning
///                       n values usable in a constant expression. detail::LobattoTable and
///                       detail::RadauTable provide them. Not constrained by a concept, so a
///                       provider without these members fails to compile.
/// \tparam n             number of points along each axis, one value per axis, each at least 1
///                       (checked at compile time). The tables of the provider check the upper
///                       end of its range at compile time.
template <typename RuleProvider, std::size_t... n>
class TensorRule {
    static_assert(sizeof...(n) > 0, "A quadrature rule needs at least one axis");
    static_assert(((n > 0) && ...), "A Gauss-Lobatto or Gauss-Radau rule needs at least one point");

    static constexpr std::size_t dim = sizeof...(n); ///< Number of axes d.

    using LocalCoordView = std::span<const double>;         ///< View of one point.
    using NaturalArray = std::array<double, dim>;           ///< Stored coordinates of one point.
    using PointArray = std::array<NaturalArray, (n * ...)>; ///< Stored coordinates of all points.
    using WeightArray = std::array<double, (n * ...)>;      ///< Weights of all points.

    /// Coordinates of every point from the nodes of each axis.
    static consteval PointArray make_points() noexcept
    {
        PointArray points{};
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto index = util::unflatten<n...>(i);
            std::size_t axis = 0;
            ((points[i][axis] = RuleProvider::template points<n>()[index[axis]], ++axis), ...);
        }
        return points;
    }

    /// Weight of every point, the product of the weights of its axes.
    static consteval WeightArray make_weights() noexcept
    {
        WeightArray weights{};
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const auto index = util::unflatten<n...>(i);
            weights[i] = 1.0;
            std::size_t axis = 0;
            ((weights[i] *= RuleProvider::template weights<n>()[index[axis]], ++axis), ...);
        }
        return weights;
    }

    static constexpr PointArray points_ = make_points();    ///< Points ξ_i, which xi views.
    static constexpr WeightArray weights_ = make_weights(); ///< Weights w_i.

public:
    static constexpr std::size_t num_points = (n * ...); ///< Number of points, the product of n.

    /// Reference coordinates ξ_i of point i, one entry per axis.
    ///
    /// \param i  point index, first axis fastest
    /// \pre   i < num_points (assumed, not checked)
    /// \return a view into static storage, valid for the whole program
    static constexpr auto xi(std::size_t i) noexcept
    {
        const auto& point = points_[i];
        return LocalCoordView{point.data(), point.size()};
    }

    /// Weight w_i of point i.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    static constexpr auto weight(std::size_t i) noexcept { return weights_[i]; }

    /// Applies the rule to f and returns Σ_i w_i f(ξ_i), without any element Jacobian.
    ///
    /// f is called once per point with a view of ξ_i. If the return type R of f is an Eigen
    /// dense type (derived from Eigen::MatrixBase<R>), each value is evaluated and the sum is an
    /// Eigen::Matrix<double> with the compile-time sizes of R. Otherwise the sum has type R,
    /// starts from the value-initialized R{} and adds w_i f(ξ_i) with +=, so R{} must be the zero
    /// of R, as it is for arithmetic types.
    ///
    /// \param f  integrand, invocable with a std::span<const double>; one that returns void
    ///           fails a static_assert
    /// \pre   f does not throw (assumed). The operator is noexcept.
    /// \return the weighted sum over the points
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
            }(std::make_index_sequence<num_points>{});
        } else {
            ReturnType value{};
            for (std::size_t i = 0; i < num_points; ++i) {
                value += weights_[i] * f(xi(i));
            }
            return value;
        }
    }

    /// Creates the rule. It has no per-object state, all data is static.
    constexpr TensorRule() noexcept = default;
    /// Destroys the rule. It owns no resources.
    constexpr ~TensorRule() noexcept = default;
};

} // namespace fall_n::gauss::detail
