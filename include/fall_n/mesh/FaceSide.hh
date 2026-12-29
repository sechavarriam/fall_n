// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mesh::FaceSide, one side of a face of a mesh: the cell on that side and the number that the
/// face has in it. fall_n::Domain::face_sides gives the sides of a face.

#include <cstddef>

namespace fall_n::mesh {

/// One side of a face: a cell and the face of its reference cell that the face is.
///
/// A face on the boundary has one side and a face between two cells has two. The pair is what
/// evaluates a field of the cell on the face: the shape functions of the cell on the nodes of
/// Cell::face_nodes(face).
struct FaceSide {
    std::size_t cell{0}; ///< index of the cell in Domain::cells()
    std::size_t face{0}; ///< index of the face in the cell, below Cell::num_faces()

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const FaceSide&) const = default;
};

} // namespace fall_n::mesh
