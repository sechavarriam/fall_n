// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Tensor-product Gauss–Legendre rule on the reference cube [−1, 1]^d, gauss::Legendre.
///
/// gauss::Legendre<n...> places n_k Gauss–Legendre points on axis k and models gauss::Rule.
/// Its points and weights come from detail::CellRule, which builds them at compile time from
/// the one-dimensional tables of detail/legendre.hh.

#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <array>

#include <Eigen/Dense>

#include <fall_n/gauss/detail/CellRule.hh>

namespace fall_n::gauss {

/// Tensor-product Gauss–Legendre rule on the reference cube [−1, 1]^d.
///
/// Along axis k it uses n_k points and integrates exactly every polynomial whose degree in
/// that coordinate is at most 2 n_k − 1 [Hughes2000_FEMlinearStaticDynamic]. The rule has
/// n_0 n_1 ⋯ n_{d−1} points. Point i has the axis indices (i_0, …, i_{d−1}) with
/// i = i_0 + n_0 (i_1 + n_1 (i_2 + ⋯)), so the first axis runs fastest. Its coordinates are
/// the one-dimensional nodes of those indices and its weight is the product of their
/// one-dimensional weights, so the weights sum to 2^d. Along each axis the nodes are interior
/// to [−1, 1], ascending and symmetric about 0. With d = 1 this is the line rule of
/// gauss::Family::legendre.
///
/// The weights exclude any element Jacobian (see gauss::Rule). All data is static and built
/// at compile time, and xi, weight and the call operator are constexpr.
///
/// \tparam N  number of points along each axis, one value per dimension. Each value must lie
///            in 1..20, which the node and weight tables check at compile time.
template <std::size_t... N>
class Legendre {
    /// Compile-time table that stores the tensor-product points and weights.
    using rule_type = detail::CellRule<N...>;
    /// Reference coordinates of one point as the table stores them, one entry per axis.
    using NaturalArray = std::array<double, sizeof...(N)>;
    /// View of the reference coordinates ξ of one point, one entry per axis.
    using xi_type = std::span<const double>;

    /// The table, built once at compile time and shared by every object of this type.
    static constexpr rule_type integrator_{};

public:
    /// Number of points, the product of the point counts N of all axes.
    static constexpr std::size_t num_points = rule_type::num_points;

    /// Reference coordinates ξ_i of point i.
    ///
    /// \param i  point index in the order described for the class
    /// \pre   i < num_points (assumed, not checked)
    /// \return a view of sizeof...(N) coordinates into static storage, valid for the whole
    ///         program
    static constexpr auto xi(std::size_t i) noexcept
    {
        const auto& p = integrator_.xi(i);
        return xi_type{p.data(), p.size()};
    }

    /// Weight w_i of point i, the product of the one-dimensional weights of its axis indices.
    ///
    /// \param i  point index
    /// \pre   i < num_points (assumed, not checked)
    static constexpr auto weight(std::size_t i) noexcept { return integrator_.weight(i); }

    /// Applies the rule to f and returns Σ_i w_i f(ξ_i), without any element Jacobian.
    ///
    /// f is called once per point with an xi_type view of ξ_i. The type of the sum depends on
    /// the return type R of f:
    /// - an Eigen dense type (derived from Eigen::MatrixBase<R>): each value is evaluated and
    ///   the sum is an Eigen::Matrix<double> with the compile-time sizes of R;
    /// - double: the sum is a double accumulated from 0.0;
    /// - any other type: the sum has type R, starts from f(ξ_0) w_0 and adds the other terms
    ///   with +=, so R must support multiplication by double and +=.
    ///
    /// \param f  integrand, invocable with xi_type
    /// \pre   f does not throw (assumed). The operator is noexcept, so an exception from f
    ///        calls std::terminate.
    /// \return the weighted sum over all num_points points
    constexpr decltype(auto) operator()(std::invocable<xi_type> auto&& f) const noexcept
    {
        using ReturnType = std::invoke_result_t<decltype(f), xi_type>;

        if constexpr (std::is_base_of_v<Eigen::MatrixBase<ReturnType>, ReturnType>) {
            return integrator_([&](const NaturalArray& x) -> ReturnType {
                const xi_type xv{x.data(), x.size()};
                return f(xv).eval();
            });
        } else {
            return integrator_([&](const NaturalArray& x) {
                const xi_type xv{x.data(), x.size()};
                return f(xv);
            });
        }
    }

    /// Creates the rule. It has no per-object state, all data is static.
    constexpr Legendre() noexcept = default;
    /// Destroys the rule. It owns no resources.
    constexpr ~Legendre() noexcept = default;
};

} // namespace fall_n::gauss
