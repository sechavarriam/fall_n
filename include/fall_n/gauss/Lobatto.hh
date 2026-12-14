#pragma once

#include <fall_n/gauss/detail/lobatto.hh>
#include <fall_n/gauss/detail/LineRule.hh>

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
