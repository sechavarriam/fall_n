// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Lengths that describe the size of a mesh::Cell: mesh::extent_along, its extension along a
/// direction, mesh::largest_side, its largest side at one of its integration points, and
/// mesh::equivalent_side, the side of the cube with its measure. They read the nodes and the
/// Jacobian of the cell, so they hold for the cells of every family and for any orientation.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include <fall_n/Error.hh>
#include <fall_n/mesh/Cell.hh>

namespace fall_n::mesh {

/// Extension of a cell along a direction: max_a (x_a · n̂) − min_a (x_a · n̂) over its nodes x_a,
/// with n̂ the direction scaled to unit length.
///
/// For a straight-sided cell it is the length of its shadow on a line along the direction.
///
/// \tparam dim       spatial dimension of the cell
/// \param cell       the cell
/// \param direction  direction n, of any length but zero [-]
/// \pre   every node of the cell is bound (not checked)
/// \return the extension [L]
/// \throws fall_n::Error of kind usage when the direction is zero or not finite
template <std::size_t dim>
[[nodiscard]] double extent_along(const Cell<dim>& cell, const std::array<double, dim>& direction)
{
    double square = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        square += direction[d] * direction[d];
    }
    const double length = std::sqrt(square);
    if (!(length > 0.0) || !std::isfinite(length)) {
        throw Error{ErrorKind::usage,
                    "fall_n::mesh::extent_along: the direction is zero or not finite."};
    }
    std::array<double, dim> unit{};
    for (std::size_t d = 0; d < dim; ++d) {
        unit[d] = direction[d] / length;
    }
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < cell.num_nodes(); ++a) {
        double along = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            along += cell.node_point(a).coord(d) * unit[d];
        }
        low = std::min(low, along);
        high = std::max(high, along);
    }
    return high - low;
}

/// Largest side of a cell at one of its integration points: the largest extension of the cell
/// along the directions of its parametric lines there, the columns of the Jacobian J(ξ_g).
///
/// In a brick with straight edges it is the longest edge, whatever the orientation of the brick.
/// In a distorted cell the parametric lines change from point to point, and so may the side.
///
/// \tparam dim   spatial dimension of the cell
/// \param cell   the cell
/// \param point  index g of the integration point, below cell.num_points() (not checked)
/// \pre   every node of the cell is bound (not checked)
/// \return the largest side [L]
/// \throws fall_n::Error of kind usage when a column of the Jacobian is zero, a degenerate cell
template <std::size_t dim>
[[nodiscard]] double largest_side(const Cell<dim>& cell, std::size_t point)
{
    const auto jacobian = cell.jacobian(cell.xi(point));
    double largest = 0.0;
    for (std::size_t k = 0; k < cell.tdim(); ++k) {
        std::array<double, dim> line{};
        for (std::size_t d = 0; d < dim; ++d) {
            line[d] = jacobian(static_cast<Eigen::Index>(d), static_cast<Eigen::Index>(k));
        }
        largest = std::max(largest, extent_along(cell, line));
    }
    return largest;
}

/// Side of the cube with the measure of the cell: |Ω_e|^(1/d), with d the topological dimension
/// of the cell. The square root of the area of a surface cell, the cube root of the volume of a
/// solid cell.
///
/// The measure is the integral of 1 with the quadrature rule of the cell.
///
/// \tparam dim  spatial dimension of the cell
/// \param cell  the cell
/// \pre   every node of the cell is bound (not checked)
/// \return the equivalent side [L]
template <std::size_t dim>
[[nodiscard]] double equivalent_side(const Cell<dim>& cell)
{
    const double measure = cell.integrate([](std::span<const double>) { return 1.0; });
    switch (cell.tdim()) {
    case 1:
        return measure;
    case 2:
        return std::sqrt(measure);
    default:
        return std::cbrt(measure);
    }
}

} // namespace fall_n::mesh
