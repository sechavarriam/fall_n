#ifndef FALL_N_SIMPLEX_INTEGRATOR_HH
#define FALL_N_SIMPLEX_INTEGRATOR_HH

#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include <Eigen/Dense>

#include "SimplexQuadrature.hh"

namespace fall_n::gauss {

template <std::size_t TopDim, std::size_t Order>
class SimplexRule
{
    using rule_type = decltype(detail::default_simplex<TopDim, Order>());
    using LocalCoordView = std::span<const double>;

    static constexpr rule_type rule_ = detail::default_simplex<TopDim, Order>();

public:
    static constexpr std::size_t num_points = rule_type::num_points;

    static constexpr auto xi(std::size_t i) noexcept {
        const auto& p = rule_.xi(i);
        return LocalCoordView{p.data(), p.size()};
    }

    static constexpr double weight(std::size_t i) noexcept {
        return rule_.weight(i);
    }

    constexpr decltype(auto) operator()(std::invocable<LocalCoordView> auto&& f) const noexcept {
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
            const auto& pt0 = rule_.get_point_coords(0);
            const LocalCoordView xv0{pt0.data(), pt0.size()};
            auto result = (f(xv0) * rule_.get_point_weight(0)).eval();
            for (std::size_t i = 1; i < num_points; ++i) {
                const auto& pt = rule_.get_point_coords(i);
                const LocalCoordView xv{pt.data(), pt.size()};
                result += f(xv) * rule_.get_point_weight(i);
            }
            return result;
        } else {
            const auto& pt0 = rule_.get_point_coords(0);
            const LocalCoordView xv0{pt0.data(), pt0.size()};
            auto result = f(xv0) * rule_.get_point_weight(0);
            for (std::size_t i = 1; i < num_points; ++i) {
                const auto& pt = rule_.get_point_coords(i);
                const LocalCoordView xv{pt.data(), pt.size()};
                result += f(xv) * rule_.get_point_weight(i);
            }
            return result;
        }
    }

    constexpr SimplexRule() noexcept = default;
    constexpr ~SimplexRule() noexcept = default;
};

}  // namespace fall_n::gauss

#endif // FALL_N_SIMPLEX_INTEGRATOR_HH
