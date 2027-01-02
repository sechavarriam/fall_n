// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Displacement and elem::Rotation, the fields of unknowns of the elements of solid and
/// structural mechanics (mesh::Field).

#include <cstddef>
#include <string_view>

namespace fall_n::elem {

/// Displacement of a node in the global axes, its first unknowns [L].
///
/// \tparam dim  dimension of the space, the number of components
template <std::size_t dim>
struct Displacement {
    /// Name of the field.
    static constexpr std::string_view name = "displacement";
    /// Components of the displacement [-].
    static constexpr std::size_t num_components = dim;
    /// The displacement comes first on a node.
    static constexpr int order = 0;
};

/// Rotation of a node about the global axes, after its displacement [rad].
///
/// \tparam dim  dimension of the space: one rotation in the plane, three in space
template <std::size_t dim>
    requires(dim == 2 || dim == 3)
struct Rotation {
    /// Name of the field.
    static constexpr std::string_view name = "rotation";
    /// Components of the rotation [-].
    static constexpr std::size_t num_components = dim == 2 ? 1 : 3;
    /// The rotation follows the displacement.
    static constexpr int order = 1;
};

} // namespace fall_n::elem
