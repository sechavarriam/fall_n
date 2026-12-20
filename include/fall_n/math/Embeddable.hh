// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The concept Embeddable, the admissible spatial dimensions of the library.

#include <cstddef>

namespace fall_n::math {

/// Spatial dimension D of an entity of the three-dimensional affine space of the physical
/// problem: a point, a cell or a tensor index range.
///
/// A value D models Embeddable when 1 ≤ D ≤ 3. The tensor classes, the cells and the
/// kinematic functions of the library require it because their Voigt index maps,
/// closed-form determinants and closed-form inverses are written for one, two and three
/// dimensions only.
///
/// \tparam D  candidate spatial dimension
template <std::size_t D>
concept Embeddable = (D >= 1 && D <= 3);

} // namespace fall_n::math
