#ifndef FALL_N_GAUSS_LOBATTO_CELL_INTEGRATOR_HH
#define FALL_N_GAUSS_LOBATTO_CELL_INTEGRATOR_HH

#include "GaussLobattoNodes.hh"
#include "GaussLobattoWeights.hh"
#include "LineQuadratureIntegrator.hh"

namespace fall_n::gauss {

namespace detail {

struct LobattoTable {
    template <std::size_t n>
    static consteval auto points() {
        return lobatto_points<n>();
    }

    template <std::size_t n>
    static consteval auto weights() {
        return lobatto_weights<n>();
    }
};

}  // namespace detail

template <std::size_t n>
using Lobatto =
    detail::LineRule<detail::LobattoTable, n>;

}  // namespace fall_n::gauss

#endif // FALL_N_GAUSS_LOBATTO_CELL_INTEGRATOR_HH
