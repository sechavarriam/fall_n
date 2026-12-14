#pragma once

#include <cstddef>

namespace fall_n::math {

/// The dimension D of an entity of the three-dimensional affine space of the
/// physical problem (a point, a cell or a tensor index range): 1 <= D <= 3.
template <std::size_t D>
concept Embeddable = (D >= 1 && D <= 3);

}  // namespace fall_n::math
