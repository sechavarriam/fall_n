// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Partition of the cells of a mesh among the ranks of a communicator, mesh::bisect_centers:
/// recursive bisection of the centers of the cells [BergerBokhari1987_PartitioningStrategy].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <numeric>
#include <span>
#include <vector>

#include <fall_n/Error.hh>

namespace fall_n::mesh {

namespace detail {

/// Input of a bisection, shared by its levels.
template <std::size_t dim>
struct CenterSet {
    std::span<const std::array<double, dim>> centers; ///< center of each cell [L]
    std::span<const double> weights;                  ///< weight of each cell, or empty for 1

    /// Weight of cell e [-].
    [[nodiscard]] double weight(std::size_t e) const noexcept
    {
        return weights.empty() ? 1.0 : weights[e];
    }

    /// Axis along which a set of cells is longest; the first of them in a tie.
    [[nodiscard]] std::size_t longest_axis(std::span<const std::size_t> cells) const noexcept
    {
        std::size_t axis = 0;
        double longest = -1.0;
        for (std::size_t k = 0; k < dim; ++k) {
            const auto [low, high] = std::ranges::minmax_element(
                cells, {}, [&](std::size_t e) { return centers[e][k]; });
            const double extent = centers[*high][k] - centers[*low][k];
            if (extent > longest) {
                longest = extent;
                axis = k;
            }
        }
        return axis;
    }
};

/// Gives the parts first … first + num_parts − 1 to a set of cells, which it reorders.
template <std::size_t dim>
void bisect(const CenterSet<dim>& set,
            std::span<std::size_t> cells,
            int first,
            int num_parts,
            std::vector<int>& part)
{
    if (cells.empty()) {
        return;
    }
    if (num_parts == 1) {
        for (const std::size_t e : cells) {
            part[e] = first;
        }
        return;
    }

    // The cells in order along the longest axis. The index settles a tie, so that the order
    // does not depend on the one that the cells came in.
    const std::size_t axis = set.longest_axis(cells);
    std::ranges::sort(cells, [&](std::size_t a, std::size_t b) {
        const double x_a = set.centers[a][axis];
        const double x_b = set.centers[b][axis];
        return x_a < x_b || (x_a == x_b && a < b);
    });

    // The cut whose weight is closest to the share of the lower parts. Each side keeps at least
    // one cell per part when there are enough cells.
    const int lower = num_parts / 2;
    double total = 0.0;
    for (const std::size_t e : cells) {
        total += set.weight(e);
    }
    const double target = total * static_cast<double>(lower) / static_cast<double>(num_parts);
    const auto upper = static_cast<std::size_t>(num_parts - lower);
    const bool enough = cells.size() >= static_cast<std::size_t>(num_parts);
    const std::size_t fewest = enough ? static_cast<std::size_t>(lower) : 0;
    const std::size_t most = enough ? cells.size() - upper : cells.size();
    std::size_t cut = 0;
    double below = 0.0;
    while (cut < most) {
        const double next = below + set.weight(cells[cut]);
        if (cut >= fewest && std::abs(next - target) >= std::abs(below - target)) {
            break;
        }
        below = next;
        ++cut;
    }

    bisect(set, cells.first(cut), first, lower, part);
    bisect(set, cells.subspan(cut), first + lower, num_parts - lower, part);
}

} // namespace detail

/// Part of each cell of a mesh, by recursive bisection of the centers of the cells.
///
/// Each level cuts the set of cells across its longest axis, at the place that shares the weight
/// between the two sides in proportion to the parts that they receive
/// [BergerBokhari1987_PartitioningStrategy]. It reads coordinates and weights alone, so it takes
/// meshes of any cells, and it gives the same parts on every rank that calls it with the same
/// input.
///
/// \tparam dim  dimension of the space
/// \param centers    center of each cell [L]
/// \param weights    weight of each cell, not negative, such as its cost; empty for equal weights
/// \param num_parts  number of parts, positive
/// \return the part of each cell, 0 … num_parts − 1. With fewer cells than parts some parts have
///         none
/// \throws fall_n::Error of kind usage when num_parts is not positive, when the weights are not
///         as many as the cells, or when one is negative or not a number
template <std::size_t dim>
[[nodiscard]] std::vector<int> bisect_centers(std::span<const std::array<double, dim>> centers,
                                              std::span<const double> weights,
                                              int num_parts)
{
    if (num_parts < 1) {
        throw Error{
            ErrorKind::usage,
            std::format("fall_n::mesh::bisect_centers: {} parts were asked for", num_parts)};
    }
    if (!weights.empty() && weights.size() != centers.size()) {
        throw Error{ErrorKind::usage,
                    std::format("fall_n::mesh::bisect_centers: {} weights for {} cells",
                                weights.size(), centers.size())};
    }
    if (!std::ranges::all_of(weights, [](double w) { return w >= 0.0; })) {
        throw Error{ErrorKind::usage,
                    "fall_n::mesh::bisect_centers: a weight is negative or not a number"};
    }

    std::vector<int> part(centers.size(), 0);
    std::vector<std::size_t> cells(centers.size());
    std::iota(cells.begin(), cells.end(), std::size_t{0});
    detail::bisect(detail::CenterSet<dim>{centers, weights}, cells, 0, num_parts, part);
    return part;
}

} // namespace fall_n::mesh
