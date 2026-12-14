#pragma once

// =============================================================================
//  index.hh — flat ↔ multi-index converters for tensor-product layouts
// =============================================================================
//
//  md_index_2_list<N...> and list_2_md_index<N...> map between a flat offset
//  and a multi-index over a tensor-product grid.  The template pack N... are
//  the per-dimension extents (Nx, Ny, Nz, ...).  The flattening is ROW-MAJOR:
//    flat = ((i0)·N1 + i1)·N2 + i2 ...
//  These drive tensor-product Gauss quadrature (CellQuadrature) and Lagrange
//  node numbering (Cell, LagrangeInterpolation, GaussLegendreWeights); a wrong
//  convention silently permutes quadrature points and nodes.  The valid flat
//  range is [0, ∏N − 1]; list_2_md_index returns a zero-filled tuple when out
//  of range.
//
// =============================================================================

#include <algorithm>
#include <iostream>
#include <array>
#include <functional>
#include <ranges>

namespace fall_n::util {



// Inverse of unflatten: the first index runs fastest (column-major).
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


template <std::size_t... N> //<Nx, Ny, Nz ,...> 
static inline constexpr std::array<std::size_t, sizeof...(N)>
unflatten(const std::size_t index) {
  
  using IndexTuple = std::array<std::size_t, sizeof...(N)>;

  constexpr std::size_t dim = sizeof...(N);

  IndexTuple array_limits{N...};
  IndexTuple md_index; // to return.

  std::size_t num_positions =
      std::ranges::fold_left(array_limits, 1, std::multiplies<int>());

  if (index >= num_positions) {
    std::cerr << "list_2_md_index: index out of range; returning zero array.\n";
    return IndexTuple{0};
  }

  std::integral auto divisor = num_positions/int(array_limits.back()); // TODO: Check if this is integer division or
                                                                       // use concepts
  std::integral auto I = index;

  for (auto n = dim - 1; n > 0; --n) {
    md_index[n] =
        I / divisor; // TODO: Check if this is integer division or use concepts
    I %= divisor;
    divisor /= array_limits[n - 1];
  }
  md_index[0] = I;

  return md_index;
}; // TODO:  IN CELL TOO (REMOVE BOTH AND MOVE TO UTILS)


}
