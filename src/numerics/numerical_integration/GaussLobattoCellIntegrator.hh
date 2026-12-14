#ifndef FALL_N_GAUSS_LOBATTO_CELL_INTEGRATOR_HH
#define FALL_N_GAUSS_LOBATTO_CELL_INTEGRATOR_HH

#include "GaussLobattoNodes.hh"
#include "GaussLobattoWeights.hh"
#include "LineQuadratureIntegrator.hh"

namespace fall_n::gauss {

namespace detail {

struct GaussLobattoRuleProvider {
    template <std::size_t n>
    static consteval auto evaluation_points() {
        return lobatto_points<n>();
    }

    template <std::size_t n>
    static consteval auto weights() {
        return lobatto_weights<n>();
    }
};

}  // namespace detail

template <std::size_t n>
using GaussLobattoCellIntegrator =
    detail::LineQuadratureIntegrator<detail::GaussLobattoRuleProvider, n>;

}  // namespace fall_n::gauss

#endif // FALL_N_GAUSS_LOBATTO_CELL_INTEGRATOR_HH
