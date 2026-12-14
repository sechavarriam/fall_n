#ifndef FALL_N_BEAM_AXIS_QUADRATURE_HH
#define FALL_N_BEAM_AXIS_QUADRATURE_HH

#include <array>
#include <cstddef>
#include <string_view>

#include <fall_n/util/Label.hh>
#include "GaussLegendreCellIntegrator.hh"
#include "GaussLobattoCellIntegrator.hh"
#include "GaussRadauCellIntegrator.hh"

namespace fall_n::gauss {

enum class Family {
    legendre,
    lobatto,
    radau_left,
    radau_right
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<Family>, 4>
labels(Family) noexcept
{
    using enum Family;
    return {{{legendre, "legendre"},
             {lobatto, "lobatto"},
             {radau_left, "radau_left"},
             {radau_right, "radau_right"}}};
}
static_assert(fall_n::util::is_complete(labels(Family{})));

}  // namespace fall_n::gauss

namespace fall_n::gauss::detail {

template <Family Family, std::size_t n>
struct RuleFor;

template <std::size_t n>
struct RuleFor<Family::legendre, n> {
    using type = Legendre<n>;
};

template <std::size_t n>
struct RuleFor<Family::lobatto, n> {
    using type = Lobatto<n>;
};

template <std::size_t n>
struct RuleFor<Family::radau_left, n> {
    using type = Radau<n, Endpoint::left>;
};

template <std::size_t n>
struct RuleFor<Family::radau_right, n> {
    using type = Radau<n, Endpoint::right>;
};

}  // namespace fall_n::gauss::detail

namespace fall_n::gauss {

template <Family Family, std::size_t n>
using BeamAxisQuadratureT = typename detail::RuleFor<Family, n>::type;

template <Family Family, std::size_t n>
struct FamilyTraits {
    static constexpr std::size_t num_points = n;
    static constexpr bool has_left_end =
        (Family == Family::lobatto ||
         Family == Family::radau_left) &&
        (n >= 2);
    static constexpr bool has_right_end =
        (Family == Family::lobatto ||
         Family == Family::radau_right) &&
        (n >= 2);
    static constexpr int exact_degree = []() constexpr {
        if constexpr (n == 1) {
            return 1;
        } else if constexpr (Family == Family::legendre) {
            return static_cast<int>(2 * n - 1);
        } else if constexpr (Family == Family::lobatto) {
            return static_cast<int>(2 * n - 3);
        } else {
            return static_cast<int>(2 * n - 2);
        }
    }();
};

}  // namespace fall_n::gauss

#endif // FALL_N_BEAM_AXIS_QUADRATURE_HH
