// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Map from fall_n cells to VTK cells: cell_type gives the VTK cell type from the topological
/// dimension and the node count, node_ordering_into the permutation from the VTK node order to
/// the local node order of fall_n, ordered_node_ids the node ids of a cell in VTK order, and
/// split_cell the linear cells that stand for a cell of high degree [vtkBook]. Only this header
/// includes the VTK cell-type constants.

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <utility>

#include <vtkCellType.h>
#include <vtkType.h>

namespace fall_n::io::vtk {

/// VTK cell type of a cell with topological dimension top_dim and num_nodes nodes.
///
/// The pair identifies the cells that fall_n builds with equal node counts on every axis:
///   - top_dim 1: 2 VTK_LINE, 3 VTK_QUADRATIC_EDGE, any other count VTK_LAGRANGE_CURVE;
///   - top_dim 2: 3 VTK_TRIANGLE, 4 VTK_QUAD, 6 VTK_QUADRATIC_TRIANGLE, 8 VTK_QUADRATIC_QUAD,
///     9 VTK_BIQUADRATIC_QUAD, any other count VTK_LAGRANGE_QUADRILATERAL;
///   - top_dim 3: 4 VTK_TETRA, 8 VTK_HEXAHEDRON, 10 VTK_QUADRATIC_TETRA,
///     20 VTK_QUADRATIC_HEXAHEDRON, 27 VTK_TRIQUADRATIC_HEXAHEDRON, any other count
///     VTK_LAGRANGE_HEXAHEDRON;
///   - any other top_dim: VTK_EMPTY_CELL.
///
/// Cells with the same pair are not told apart: a cell with different node counts per axis (2 × 3
/// nodes reads as a quadratic triangle) gets a wrong type. split_cell writes such a cell, and any
/// other whose nodes form a lattice that no tabulated type has, as linear cells.
///
/// \param top_dim    topological dimension of the cell: 1 line, 2 surface, 3 volume [-]
/// \param num_nodes  number of nodes of the cell [-]
/// \return the VTK cell type id, a VTKCellType value
inline constexpr unsigned int cell_type(std::size_t top_dim, std::size_t num_nodes)
{
    if (top_dim == 1) {
        if (num_nodes == 2)
            return VTK_LINE;
        if (num_nodes == 3)
            return VTK_QUADRATIC_EDGE;
        return VTK_LAGRANGE_CURVE;
    }
    if (top_dim == 2) {
        if (num_nodes == 3)
            return VTK_TRIANGLE;
        if (num_nodes == 4)
            return VTK_QUAD;
        if (num_nodes == 8)
            return VTK_QUADRATIC_QUAD;
        if (num_nodes == 6)
            return VTK_QUADRATIC_TRIANGLE;
        if (num_nodes == 9)
            return VTK_BIQUADRATIC_QUAD;
        return VTK_LAGRANGE_QUADRILATERAL;
    }
    if (top_dim == 3) {
        if (num_nodes == 4)
            return VTK_TETRA;
        if (num_nodes == 8)
            return VTK_HEXAHEDRON;
        if (num_nodes == 10)
            return VTK_QUADRATIC_TETRA;
        if (num_nodes == 20)
            return VTK_QUADRATIC_HEXAHEDRON;
        if (num_nodes == 27)
            return VTK_TRIQUADRATIC_HEXAHEDRON;
        return VTK_LAGRANGE_HEXAHEDRON;
    }
    return VTK_EMPTY_CELL;
}

/// Writes the permutation from VTK node order to fall_n local node order into `out`.
///
/// Entry v of `out` is the fall_n local index of the node that VTK expects at position v, so
/// the VTK connectivity of a cell is node_id(out[v]) for v = 0, …, num_nodes − 1. The local
/// orders it assumes are those of fall_n: Lagrange cells on [−1, 1]^d with the first axis
/// fastest, flat = i₀ + n i₁ + n² i₂; simplices with the vertices first and then the edge
/// midpoints of the pairs (0, 1), (0, 2), …, in lexicographic order; serendipity cells of
/// degree 2 with the corners counterclockwise, then the edge midpoints, which is already the
/// VTK order. Tabulated cases:
///   - line of 2 (identity) and 3 nodes (end nodes first, then the midpoint);
///   - triangle of 3 (identity) and 6 nodes (midpoints reordered to 0–1, 1–2, 2–0);
///   - quadrilateral of 4 and 9 nodes (tensor order to the counterclockwise corners, then for
///     9 nodes the mid-edges and the center) and of 8 nodes (identity);
///   - tetrahedron of 4 (identity) and 10 nodes (midpoints reordered to 0–1, 1–2, 0–2, 0–3,
///     1–3, 2–3);
///   - hexahedron of 8 and 27 nodes (tensor order to the VTK corners, mid-edges, face centers
///     and body center) and of 20 nodes (identity).
/// Any other pair gets the identity, which is not the VTK order of VTK_LAGRANGE_CURVE,
/// VTK_LAGRANGE_QUADRILATERAL and VTK_LAGRANGE_HEXAHEDRON. split_cell writes the cells of those
/// degrees as linear ones.
///
/// Known limitation: the 4- and 8-node maps assume tensor order, which a degree-1 serendipity
/// cell (corners counterclockwise) does not use.
///
/// \param top_dim    topological dimension of the cell, 1 to 3 [-]
/// \param num_nodes  number of nodes of the cell [-]
/// \param out        buffer of at least num_nodes entries (not owned; not checked)
/// \return the number of entries written, num_nodes
inline std::size_t node_ordering_into(std::size_t top_dim, std::size_t num_nodes, vtkIdType* out)
{
    // Copies one tabulated permutation into `out` and returns its length.
    auto emit = [out](std::initializer_list<vtkIdType> perm) -> std::size_t {
        std::size_t n = 0;
        for (vtkIdType v : perm)
            out[n++] = v;
        return n;
    };

    // 1D ──────────────────────────────────────────────────────────────────
    if (top_dim == 1) {
        if (num_nodes == 2)
            return emit({0, 1});
        if (num_nodes == 3)
            return emit({0, 2, 1});
    }

    // 2D ──────────────────────────────────────────────────────────────────
    if (top_dim == 2) {
        if (num_nodes == 3)
            return emit({0, 1, 2}); // VTK_TRIANGLE — identity permutation
        if (num_nodes == 4)
            return emit({0, 1, 3, 2});
        if (num_nodes == 6) {
            // VTK_QUADRATIC_TRIANGLE
            // fall_n edge midpoints: (0,1)=3, (0,2)=4, (1,2)=5
            // VTK edge midpoints:    (0,1)=3, (1,2)=4, (0,2)=5
            return emit({0, 1, 2, 3, 5, 4});
        }
        if (num_nodes == 8)
            return emit({0, 1, 2, 3, 4, 5, 6, 7}); // VTK_QUADRATIC_QUAD
        if (num_nodes == 9) {
            // VTK_BIQUADRATIC_QUAD
            //
            // fall_n, first axis fastest: flat = i0 + 3*i1
            //   0=(−1,−1) 1=(0,−1) 2=(+1,−1)
            //   3=(−1, 0) 4=(0, 0) 5=(+1, 0)
            //   6=(−1,+1) 7=(0,+1) 8=(+1,+1)
            //
            // VTK: corners 0-3, mid-edges 4-7, center 8
            //   0=(−1,−1) 1=(+1,−1) 2=(+1,+1) 3=(−1,+1)
            //   4=(0,−1) 5=(+1,0) 6=(0,+1) 7=(−1,0)
            //   8=(0,0)
            return emit({0, 2, 8, 6, 1, 5, 7, 3, 4});
        }
    }

    // 3D ──────────────────────────────────────────────────────────────────
    if (top_dim == 3) {
        if (num_nodes == 4)
            return emit({0, 1, 2, 3}); // VTK_TETRA — identity permutation
        if (num_nodes == 8)
            return emit({0, 1, 3, 2, 4, 5, 7, 6});
        if (num_nodes == 27) {
            // VTK_TRIQUADRATIC_HEXAHEDRON
            //
            // fall_n, first axis fastest: flat = i0 + 3*i1 + 9*i2  on [−1,+1]³
            //   Face centers in fall_n:  4(z=−1), 10(y=−1), 12(x=−1),
            //                           14(x=+1), 16(y=+1), 22(z=+1)
            //
            // VTK face center positions 20-25:
            //   20: x=−1 → fall_n 12
            //   21: x=+1 → fall_n 14
            //   22: y=−1 → fall_n 10
            //   23: y=+1 → fall_n 16
            //   24: face(0,1,2,3) z=−1 → fall_n  4
            //   25: face(4,5,6,7) z=+1 → fall_n 22
            //
            // Checked against vtkTriQuadraticHexahedron::GetParametricCoords().
            return emit({
                0,  2,  8,  6,  18, 20, 26, 24, // corners
                1,  5,  7,  3,  19, 23, 25, 21, // mid-edge (bottom + top faces)
                9,  11, 17, 15,                 // mid-edge (z-direction)
                12, 14, 10, 16,                 // face centers (x−, x+, y−, y+)
                4,  22, 13                      // face z−, face z+, body center
            });
        }
        if (num_nodes == 10) {
            // VTK_QUADRATIC_TETRA
            // fall_n edge midpoints: (0,1)=4, (0,2)=5, (0,3)=6, (1,2)=7, (1,3)=8, (2,3)=9
            // VTK edge midpoints:    (0,1)=4, (1,2)=5, (0,2)=6, (0,3)=7, (1,3)=8, (2,3)=9
            return emit({0, 1, 2, 3, 4, 7, 5, 6, 8, 9});
        }
        if (num_nodes == 20) {
            // VTK_QUADRATIC_HEXAHEDRON: the serendipity order is the VTK order.
            return emit({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19});
        }
    }

    // Any other pair: identity permutation.
    for (std::size_t i = 0; i < num_nodes; ++i)
        out[i] = static_cast<vtkIdType>(i);
    return num_nodes;
}

/// Writes the node ids of `elem` in VTK order into `out` and returns the node count.
///
/// out[v] = elem.node_id(p[v]), with p the permutation that node_ordering_into gives for
/// (elem.tdim(), elem.num_nodes()).
///
/// \tparam ElementLike  a cell with num_nodes() → std::size_t, tdim() → std::size_t and
///                      node_id(i) → PetscInt, as mesh::Cell provides
/// \param  elem         cell whose node ids are read
/// \param  out          buffer of at least elem.num_nodes() entries (not owned; not checked)
/// \return elem.num_nodes()
/// \pre elem.num_nodes() ≤ 64, the size of the internal permutation buffer (not checked)
template <typename ElementLike>
std::size_t ordered_node_ids(const ElementLike& elem, vtkIdType* out)
{
    // Capacity of the permutation buffer: the 64 nodes of a cubic Lagrange hexahedron.
    constexpr std::size_t MAX = 64;
    vtkIdType perm[MAX];
    const auto nn = elem.num_nodes();
    const auto td = elem.tdim();
    node_ordering_into(td, nn, perm);

    for (std::size_t i = 0; i < nn; ++i) {
        out[i] = static_cast<vtkIdType>(elem.node_id(perm[i]));
    }
    return nn;
}

/// Calls write(type, ids) for each linear cell between neighboring nodes of a cell whose nodes
/// form a lattice that no tabulated VTK type has, and returns their number.
///
/// VTK draws the Lagrange types with equispaced nodes, and the nodes of a spectral cell are not.
/// The linear cells put every nodal value at its node: ∏ (n_k − 1) cells of type VTK_LINE,
/// VTK_QUAD or VTK_HEXAHEDRON for a lattice of n_k nodes per axis, the first axis fastest. It
/// returns 0 and calls nothing for a cell that VTK has a type for, which cell_type and
/// ordered_node_ids give: one with the same count on every axis, 2 or 3, or one without a
/// lattice (mesh::Cell::lattice).
///
/// \tparam CellLike  a cell with lattice() → std::span<const std::size_t> and node_id(a), as
///                   mesh::Cell provides
/// \tparam Write     callable with (unsigned int type, std::span<const vtkIdType> ids)
/// \param  cell      cell whose node ids are read
/// \param  write     receives the VTK type and the node ids of one linear cell in VTK order, a
///                   view valid during the call
/// \return the number of linear cells, 0 when the cell is not split
template <typename CellLike, typename Write>
std::size_t split_cell(const CellLike& cell, Write&& write)
{
    const std::span<const std::size_t> lattice = cell.lattice();
    const auto fits = [&](std::size_t n) { return n == lattice.front() && n <= 3; };
    if (lattice.empty() || std::ranges::all_of(lattice, fits))
        return 0;

    // Corners of a linear cell in VTK order, as offsets along the axes.
    constexpr std::array<std::array<std::size_t, 3>, 8> corners{
        {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
    constexpr std::array<unsigned int, 3> types{VTK_LINE, VTK_QUAD, VTK_HEXAHEDRON};

    std::array<std::size_t, 3> nodes{1, 1, 1};
    std::ranges::copy(lattice, nodes.begin());
    std::array<std::size_t, 3> cells{1, 1, 1};
    for (std::size_t k = 0; k < lattice.size(); ++k)
        cells[k] = nodes[k] - 1;

    const std::size_t num_corners = std::size_t{1} << lattice.size();
    std::array<vtkIdType, 8> ids{};
    for (std::size_t iz = 0; iz < cells[2]; ++iz)
        for (std::size_t iy = 0; iy < cells[1]; ++iy)
            for (std::size_t ix = 0; ix < cells[0]; ++ix) {
                for (std::size_t c = 0; c < num_corners; ++c) {
                    const std::size_t a =
                        ix + corners[c][0] +
                        nodes[0] * (iy + corners[c][1] + nodes[1] * (iz + corners[c][2]));
                    ids[c] = static_cast<vtkIdType>(cell.node_id(a));
                }
                write(types[lattice.size() - 1],
                      std::span<const vtkIdType>{ids}.first(num_corners));
            }
    return cells[0] * cells[1] * cells[2];
}

} // namespace fall_n::io::vtk
