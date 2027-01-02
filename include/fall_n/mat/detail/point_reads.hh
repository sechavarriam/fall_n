// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Reads of one point that a set of points may offer beyond mat::MaterialPoints, with the answer
/// of a set that does not offer them. A layer over any set of points and the erased block ask
/// through these functions.

#include <cstddef>

#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/SectionSnapshot.hh>

namespace fall_n::mat::detail {

/// A set whose points are sections: it gives section_snapshot(i, k).
template <class Points, class StrainType>
concept SectionSnapshots = requires(const Points& points, std::size_t i, const StrainType& k) {
    points.section_snapshot(i, k);
};

/// A set with one virgin tangent per point, initial_tangent(i).
template <class Points>
concept PointTangents =
    requires(const Points& points, std::size_t i) { points.initial_tangent(i); };

/// A set that gives the named record of the fields of a point by value, named_fields(i).
template <class Points>
concept NamedFields = requires(const Points& points, std::size_t i) { points.named_fields(i); };

/// A set that says whether a point takes internal variables, takes_variables(i).
template <class Points>
concept TakesVariables =
    requires(const Points& points, std::size_t i) { points.takes_variables(i); };

/// A set that says whether its points keep internal variables, has_memory().
template <class Points>
concept TellsMemory = requires(const Points& points) { points.has_memory(); };

/// A set that says whether promote() would accept its trials, can_promote().
template <class Points>
concept TellsPromotion = requires(const Points& points) { points.can_promote(); };

/// A set that accepts the trials of its points without evaluating a law, promote().
template <class Points>
concept PromotesTrials = requires(Points& points) { points.promote(); };

/// A set that shows the internal variables of a point by their type, variables(i).
template <class Points>
concept ShowsVariables = requires(const Points& points) { points.variables(std::size_t{0}); };

/// Section properties and fiber samples of point i at the strain k, from its committed state.
/// A set whose points are not sections gives nothing.
template <class Points, class StrainType>
[[nodiscard]] SectionSnapshot point_section_snapshot([[maybe_unused]] const Points& points,
                                                     [[maybe_unused]] std::size_t i,
                                                     [[maybe_unused]] const StrainType& k)
{
    if constexpr (SectionSnapshots<Points, StrainType>) {
        return points.section_snapshot(i, k);
    } else {
        return {};
    }
}

/// Tangent D₀ of the virgin material of point i. A set without a tangent per point has one
/// material, so it gives that of the set.
template <class Points>
[[nodiscard]] auto point_initial_tangent(const Points& points, [[maybe_unused]] std::size_t i)
{
    if constexpr (PointTangents<Points>) {
        return points.initial_tangent(i);
    } else {
        return points.initial_tangent();
    }
}

/// The named record of the fields of point i, by value. A set that does not give one is read
/// through the fields that it writes into a sink.
template <class Points>
[[nodiscard]] FieldSnapshot point_named_fields(const Points& points, std::size_t i)
{
    if constexpr (NamedFields<Points>) {
        return points.named_fields(i);
    } else {
        FieldSink all;
        points.fields(i, all);
        return named_record(all);
    }
}

/// Fills the record of a point with the fields of its law: those that the named record has
/// into named, and those of any other name into extra.
///
/// \param points   set of points
/// \param i        point
/// \param scratch  sink that this call clears and writes; one sink serves every point
/// \param named    receives the named record
/// \param extra    receives the other fields; it is not cleared
template <class Points>
void point_record_fields(
    const Points& points, std::size_t i, FieldSink& scratch, FieldSnapshot& named, FieldSink& extra)
{
    named = point_named_fields(points, i);
    scratch.clear();
    points.fields(i, scratch);
    extra_fields(scratch, extra);
}

/// Whether point i takes internal variables through set_variables. A set that does not say
/// takes them where it shows some.
template <class Points>
[[nodiscard]] bool point_takes_variables(const Points& points, std::size_t i)
{
    if constexpr (TakesVariables<Points>) {
        return points.takes_variables(i);
    } else {
        return static_cast<bool>(points.variables_ref(i));
    }
}

/// Whether the points keep internal variables, so that a commit changes them. A set that
/// does not say is taken to keep some.
template <class Points>
[[nodiscard]] bool points_have_memory([[maybe_unused]] const Points& points)
{
    if constexpr (TellsMemory<Points>) {
        return points.has_memory();
    } else {
        return true;
    }
}

/// Whether promote_points would accept the trials of the set. A set that does not say cannot.
template <class Points>
[[nodiscard]] bool points_can_promote([[maybe_unused]] const Points& points)
{
    if constexpr (TellsPromotion<Points>) {
        return points.can_promote();
    } else {
        return false;
    }
}

/// Accepts the last trial of every point without evaluating a law, when the set can do it
/// and every point has one. A set that cannot leaves its points as they were.
///
/// \return  whether the trials were accepted
template <class Points>
[[nodiscard]] bool promote_points([[maybe_unused]] Points& points)
{
    if constexpr (PromotesTrials<Points>) {
        return points.promote();
    } else {
        return false;
    }
}

} // namespace fall_n::mat::detail
