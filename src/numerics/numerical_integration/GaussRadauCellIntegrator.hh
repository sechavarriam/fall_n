#ifndef FALL_N_GAUSS_RADAU_CELL_INTEGRATOR_HH
#define FALL_N_GAUSS_RADAU_CELL_INTEGRATOR_HH

#include "GaussRadauNodes.hh"
#include "GaussRadauWeights.hh"
#include "LineQuadratureIntegrator.hh"

namespace fall_n::gauss {

namespace detail {

template <Endpoint Endpoint>
struct RadauTable {
    template <std::size_t n>
    static consteval auto points() {
        return radau_points<n, Endpoint>();
    }

    template <std::size_t n>
    static consteval auto weights() {
        return radau_weights<n, Endpoint>();
    }
};

}  // namespace detail

template <std::size_t n, Endpoint Endpoint = Endpoint::left>
using Radau =
    detail::LineRule<detail::RadauTable<Endpoint>, n>;

}  // namespace fall_n::gauss

#endif // FALL_N_GAUSS_RADAU_CELL_INTEGRATOR_HH
