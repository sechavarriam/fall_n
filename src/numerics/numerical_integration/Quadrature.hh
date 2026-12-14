#ifndef FN_GAUSS_QUADRATURE
#define FN_GAUSS_QUADRATURE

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

// in clang, print
#ifdef __clang__ 
#include <format>
#include <print>
#endif

#include "GaussLegendreNodes.hh"
#include "GaussLegendreWeights.hh"

#include <fall_n/util/index.hh>


namespace fall_n::gauss {

template<std::size_t nPoints> 
using defaultWeightContainer = std::array<double, nPoints>;

template<std::size_t nPoints> 
using defaultPointsContainer = std::array<double, nPoints>;

}  // namespace fall_n::gauss

namespace fall_n::gauss::detail {

template<std::size_t nPoints, typename P=defaultPointsContainer<nPoints>, typename W=defaultWeightContainer<nPoints>>
class PointTable{
    public:

    P points;
    W weights   ; 

    template<std::invocable<decltype(points[0])> F>
    constexpr decltype(auto) operator()(F&& function2eval) const noexcept {
        using returnType = std::invoke_result_t<F, decltype(points[0])>;

        static_assert(!std::is_same_v<returnType, void>,
                      "Quadrature requires a callable that returns a value.");

        if constexpr(std::is_same_v<returnType,double>) {
            return std::inner_product(weights.begin(), weights.end(), points.begin(), double(0.0),  std::plus<>(),
                [&](const auto& w, const auto& x){
                return w*function2eval(x);});
        }
        else if constexpr(std::is_base_of_v<Eigen::MatrixBase<returnType>, returnType>) // Eigen Matrices and Vectors 
        {
            using MatrixType = Eigen::Matrix<double, returnType::RowsAtCompileTime, returnType::ColsAtCompileTime>;
            return [&]<std::size_t... I>(std::index_sequence<I...>)->MatrixType{
                return ((function2eval(points[I])*weights[I]) + ...);
            }(std::make_index_sequence<nPoints>{});
        }
        else //default
        {
            returnType result = function2eval(points[0])*weights[0];  
            for(std::size_t i = 1; i < nPoints; ++i) {
                result += function2eval(points[i])*weights[i];}
            return result;       
            }
    }

    constexpr PointTable(){};
    constexpr ~PointTable(){};

};

}  // namespace fall_n::gauss::detail



#endif
