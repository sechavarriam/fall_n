#ifndef FALL_N_GAUSS_LEGENDRE_CELL_INTEGRATOR_HH
#define FALL_N_GAUSS_LEGENDRE_CELL_INTEGRATOR_HH

#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include <Eigen/Dense>

#include "CellQuadrature.hh"

namespace fall_n::gauss {

template <std::size_t... N>
class Legendre
{
    using CellQuadrature = detail::CellRule<N...>;
    using NaturalArray   = std::array<double, sizeof...(N)>;
    using xi_type = std::span<const double>;

    static constexpr CellQuadrature integrator_{};

public:
    static constexpr std::size_t num_points = CellQuadrature::num_points;

    static constexpr auto xi(std::size_t i) noexcept {
        const auto& p = integrator_.get_point_coords(i);
        return xi_type{p.data(), p.size()};
    }

    static constexpr auto weight(std::size_t i) noexcept {
        return integrator_.get_point_weight(i);
    }

    constexpr decltype(auto) operator()(std::invocable<xi_type> auto&& f) const noexcept {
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

    constexpr Legendre() noexcept = default;
    constexpr ~Legendre() noexcept = default;
};

}  // namespace fall_n::gauss

#endif // FALL_N_GAUSS_LEGENDRE_CELL_INTEGRATOR_HH
