// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// xfem::EnrichedDisplacement, the field of the enriched unknowns of a crack plane on a node,
/// and enrich, which adds it to a set of nodes.

#include <cstddef>
#include <format>
#include <string_view>

#include <fall_n/DofMap.hh>
#include <fall_n/Error.hh>

namespace fall_n::xfem {

/// Enriched unknowns a_{pI} of node I for the crack plane p, one vector per plane [L].
///
/// The field repeats on a node under the id of each plane that enriches it (CrackPlane::id),
/// the tag of DofMap. The unknowns of a node are its displacement and then the vectors of its
/// planes, in the order in which the elements list the planes: with two planes a node of a
/// solid carries q_I = [u_x, u_y, u_z, a1_x, a1_y, a1_z, a2_x, a2_y, a2_z].
///
/// \tparam dim  dimension of the space, the number of components
template <std::size_t dim>
struct EnrichedDisplacement {
    /// Name of the field.
    static constexpr std::string_view name = "enriched_displacement";
    /// Components of the enriched vector of one plane [-].
    static constexpr std::size_t num_components = dim;
};

/// Adds the enriched unknowns of one crack plane to every masked node.
///
/// Call it between the constructor of the model and Model::setup(), on Model::dof_map(), to
/// enrich nodes that no element of the model enriches by itself. A masked node that carries the
/// field for the plane already is left as it is.
///
/// \tparam dim           dimension of the space
/// \tparam EnrichedMask  sized range indexed by node id whose entries convert to bool, such as
///                       the std::vector<bool> of mark_enriched
/// \param map            map of the model
/// \param enriched_mask  one flag per node, from node 0 on
/// \param plane          id of the crack plane
/// \return number of masked nodes
/// \throws fall_n::Error of kind usage for a masked node that the mesh does not have, and after
///         Model::setup()
template <std::size_t dim, typename EnrichedMask>
std::size_t enrich(DofMap& map, const EnrichedMask& enriched_mask, int plane = 1)
{
    std::size_t count = 0;
    for (std::size_t node = 0; node < enriched_mask.size(); ++node) {
        if (static_cast<bool>(enriched_mask[node])) {
            map.declare<EnrichedDisplacement<dim>>(node, plane);
            ++count;
        }
    }
    return count;
}

} // namespace fall_n::xfem
