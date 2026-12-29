// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Numbers the unknowns of elements that belong to no model.
#pragma once

#include <utility>

#include <fall_n/DofMap.hh>

namespace fall_n::test {

/// Has the elements declare their fields on a map, numbers the unknowns and gives every
/// element the indices of its own, as Model does. Returns the map.
///
/// map is DofMap{domain} for elements of a domain, and DofMap{n} for elements on n loose nodes
/// with the ids 0 to n − 1.
template <class... Elements>
DofMap number_dofs(DofMap map, Elements&... elements)
{
    (elements.declare_dofs(map), ...);
    map.set_up();
    (elements.index_dofs(std::as_const(map)), ...);
    return map;
}

} // namespace fall_n::test
