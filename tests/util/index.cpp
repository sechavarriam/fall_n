// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// util::flatten and util::unflatten number a tensor-product grid with the first index
// fastest, and each is the inverse of the other.

#include <cstddef>

#include "doctest.h"

#include <fall_n/util/index.hh>

using fall_n::util::flatten;
using fall_n::util::unflatten;

TEST_CASE("unflatten runs the first index fastest")
{
    CHECK(unflatten<2, 3>(0) == std::array<std::size_t, 2>{0, 0});
    CHECK(unflatten<2, 3>(1) == std::array<std::size_t, 2>{1, 0});
    CHECK(unflatten<2, 3>(2) == std::array<std::size_t, 2>{0, 1});
    CHECK(unflatten<2, 3>(5) == std::array<std::size_t, 2>{1, 2});
}

TEST_CASE("flatten inverts unflatten")
{
    for (std::size_t i = 0; i < 2 * 3 * 4; ++i) {
        const auto ijk = unflatten<2, 3, 4>(i);
        CHECK(flatten<2, 3, 4>(ijk[0], ijk[1], ijk[2]) == i);
    }
    for (std::size_t i = 0; i < 5; ++i) {
        const auto ijk = unflatten<5>(i);
        CHECK(flatten<5>(ijk[0]) == i);
    }
    CHECK(flatten<2, 3>(1, 2) == 5);
}
