// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Conversions between a flat offset and a multi-index on a tensor-product grid whose
/// extents are the template pack `N...` (Nx, Ny, Nz, ...). `unflatten` numbers the grid
/// with the first index fastest. Tensor-product Gauss rules and Lagrange cells use it to
/// order their points and nodes, so a change of convention permutes both. `flatten` is
/// its inverse.

#include <algorithm>
#include <array>
#include <functional>
#include <ranges>
#include <concepts>

#include <fall_n/util/log.hh>

namespace fall_n::util {

/// Flat offset of a multi-index on a grid with extents `N...`, first index fastest.
///
/// The numbering is column-major, the inverse of `unflatten`:
/// unflatten<N...>(flatten<N...>(i₀, …, i_{d−1})) = (i₀, …, i_{d−1}).
///
/// flat = i₀ + N₀·(i₁ + N₁·(i₂ + … + N_{d−2}·i_{d−1}))
///
/// \tparam N   Extent of each dimension, first to last [-].
/// \param  ijk One index per dimension, first to last. Each is converted to `std::size_t`.
/// \return The flat offset, in [0, ∏N − 1] when every index is in range.
/// \pre `sizeof...(N) == sizeof...(ijk)`. Checked at compile time by the requires clause.
/// \pre 0 ≤ iₖ < Nₖ for every k. Assumed, not checked.
template <std::size_t... N>
static inline constexpr std::size_t flatten(auto... ijk)
    requires(sizeof...(N) == sizeof...(ijk))
{
    constexpr std::size_t dim = sizeof...(N);

    const std::array<std::size_t, dim> array_limits{N...};
    const std::array<std::size_t, dim> md_index{static_cast<std::size_t>(ijk)...};

    std::size_t n = md_index[dim - 1];
    for (std::size_t k = dim - 1; k-- > 0;) {
        n = n * array_limits[k] + md_index[k];
    }

    return n;
}

/// Multi-index of a flat offset on a grid with extents `N...`, first index fastest.
///
/// The numbering is column-major. Tensor-product Gauss rules and Lagrange cells use it to
/// order their points and nodes. An offset outside the grid logs an error
/// (`Level::error`) and yields the zero multi-index.
///
/// flat = i₀ + N₀·(i₁ + N₁·(i₂ + … + N_{d−2}·i_{d−1}))
///
/// \tparam N     Extent of each dimension, first to last [-].
/// \param  index Flat offset to convert.
/// \return The multi-index (i₀, …, i_{d−1}) with 0 ≤ iₖ < Nₖ, or all zeros when
///         `index ≥ ∏N`.
/// \pre `sizeof...(N) ≥ 1`. Assumed, not checked.
/// \pre ∏N fits in an `int`, because the product is accumulated with
///      `std::multiplies<int>`. Assumed, not checked.
template <std::size_t... N> //<Nx, Ny, Nz ,...>
static inline constexpr std::array<std::size_t, sizeof...(N)> unflatten(const std::size_t index)
{

    using IndexTuple = std::array<std::size_t, sizeof...(N)>;

    constexpr std::size_t dim = sizeof...(N);

    IndexTuple array_limits{N...};
    IndexTuple md_index; // to return.

    std::size_t num_positions = std::ranges::fold_left(array_limits, 1, std::multiplies<int>());

    if (index >= num_positions) {
        util::error("util::unflatten", "index out of range; returning zero array.");
        return IndexTuple{0};
    }

    // Exact integer division, because the product of the extents is a multiple of each.
    std::integral auto divisor = num_positions / int(array_limits.back());
    std::integral auto I = index;

    for (auto n = dim - 1; n > 0; --n) {
        md_index[n] = I / divisor; // Integer division.
        I %= divisor;
        divisor /= array_limits[n - 1];
    }
    md_index[0] = I;

    return md_index;
};

}
