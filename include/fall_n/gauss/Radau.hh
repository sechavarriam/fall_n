#pragma once

#include <fall_n/gauss/detail/radau.hh>
#include <fall_n/gauss/detail/LineRule.hh>

namespace fall_n::gauss {

namespace detail {

template <Endpoint endpoint>
struct RadauTable {
    template <std::size_t n>
    static consteval auto points() {
        return radau_points<n, endpoint>();
    }

    template <std::size_t n>
    static consteval auto weights() {
        return radau_weights<n, endpoint>();
    }
};

}  // namespace detail

template <std::size_t n, Endpoint endpoint = Endpoint::left>
using Radau =
    detail::LineRule<detail::RadauTable<endpoint>, n>;

}  // namespace fall_n::gauss
