// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mesh::Field, the concept of a field of unknowns that the nodes of a mesh carry, and
/// mesh::DofRange, the consecutive indices of the unknowns of one node.

#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <string_view>

#include <petscsys.h>

namespace fall_n::mesh {

/// A field of unknowns that the nodes of a mesh carry.
///
/// A field is a type, so a misspelled field does not compile. It has two static members:
///
/// - `name`, the text that names the field in the DM of the model, in the solver options and
///   for a caller that knows its fields at run time only.
/// - `num_components`, the number of unknowns of the field on one node, at least 1.
///
/// An optional static member `order`, an int, places the field among the others of a node
/// (field_order). The library gives elem::Displacement, elem::Rotation and
/// xfem::EnrichedDisplacement. A program adds its own:
///
/// \code
/// struct Temperature {
///     static constexpr std::string_view name = "temperature";
///     static constexpr std::size_t num_components = 1;
/// };
/// \endcode
///
/// \tparam F  candidate type
template <typename F>
concept Field = requires {
    { F::name } -> std::convertible_to<std::string_view>;
    { F::num_components } -> std::convertible_to<std::size_t>;
    requires(F::num_components > 0);
};

namespace detail {

/// Field that says its place among the fields of a node, through a static member `order`.
///
/// \tparam F  field type
template <typename F>
concept OrderedField = Field<F> && requires {
    { F::order } -> std::convertible_to<int>;
};

} // namespace detail

/// Place of a field among the fields of a node: its member `order`, or the largest int without
/// one. The unknowns of a node follow increasing order.
///
/// \tparam F  the field
template <Field F>
[[nodiscard]] consteval int field_order() noexcept
{
    if constexpr (detail::OrderedField<F>) {
        return F::order;
    } else {
        return std::numeric_limits<int>::max();
    }
}

/// Consecutive indices of unknowns, a range of PetscInt that stores its two ends alone.
///
/// Entry k is the first index plus k, so the range is indexed, sized and iterated as an array
/// is. DofMap::dofs returns it.
using DofRange = std::ranges::iota_view<PetscInt, PetscInt>;

} // namespace fall_n::mesh
