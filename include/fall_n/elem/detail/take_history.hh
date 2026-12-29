// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::detail::take_history, which gives a set of material points the committed history of
/// another set. The elements use it in their take_history(other).

#include <cstddef>

#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/detail/point_reads.hh>

namespace fall_n::elem::detail {

/// Whether a failure criterion has a demand at some point: it followed an accepted increment, and
/// what it keeps of it belongs to the history of the point.
///
/// A demand of zero does not prove that a criterion is virgin: one that keeps memory below its
/// threshold reports none, and what it keeps does not pass. mat::StrainLimit and mat::Envelope
/// keep nothing while their demand is zero.
///
/// \tparam Points  set of material points, a mat::MaterialPoints
template <class Points>
[[nodiscard]] bool has_demand([[maybe_unused]] const Points& points)
{
    if constexpr (fall_n::mat::DemandPoints<Points>) {
        for (std::size_t gp = 0; gp < points.num_points(); ++gp) {
            if (points.demand(gp) != 0.0) {
                return true;
            }
        }
    }
    return false;
}

/// Gives the points the committed history of another set of the same type, and discards their
/// trial.
///
/// Points that take internal variables from outside (set_variables) receive those of the source
/// and keep their own law. A set that does not, such as the fibers of a section, is copied
/// whole, laws included, and only when both sets have the same virgin tangent: with another one
/// the copy would replace the material in silence. A set whose failure criterion has a demand is
/// copied whole too, because set_variables leaves out what the criterion keeps.
///
/// The host context of a point, such as the length of its band, belongs to its cell. The caller
/// makes sure that the two sets stand on the same cell.
///
/// \tparam Points  set of material points, a mat::MaterialPoints
/// \param points   points that receive the history
/// \param source   points that give it; they do not change
/// \return false when the history cannot pass, and then points does not change: the sets have
///         other numbers of points, only one of them has internal variables, or the points take
///         none and their virgin tangents differ
/// \throws fall_n::Error of kind usage when the laws of the two sets keep internal variables of
///         different types
template <class Points>
[[nodiscard]] bool take_history(Points& points, const Points& source)
{
    const std::size_t count = points.num_points();
    if (source.num_points() != count) {
        return false;
    }
    const bool has_memory = fall_n::mat::detail::points_have_memory(points);
    if (fall_n::mat::detail::points_have_memory(source) != has_memory) {
        return false;
    }
    if (!has_memory) {
        return true;
    }

    bool takes_variables = !has_demand(source);
    for (std::size_t gp = 0; gp < count; ++gp) {
        takes_variables = takes_variables &&
                          fall_n::mat::detail::point_takes_variables(points, gp) &&
                          static_cast<bool>(source.variables_ref(gp));
    }
    if (takes_variables) {
        for (std::size_t gp = 0; gp < count; ++gp) {
            points.set_variables(gp, source.variables_ref(gp));
        }
        return true;
    }
    if (!(points.initial_tangent() == source.initial_tangent())) {
        return false;
    }
    points = source;
    points.revert();
    return true;
}

} // namespace fall_n::elem::detail
