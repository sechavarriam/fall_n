#pragma once

/// \file
/// DOF layout of a node of the shifted-Heaviside XFEM solid, xfem::DofLayout, with the node
/// index of an enriched component, the DOF count for several planes, the node test is_enriched
/// and the node update enrich, and the PETSc local and global indices of a node component that
/// the rebar tie assembles with.

#include <cstddef>
#include <string>

#include <petscis.h>
#include <petscsection.h>

#include <fall_n/Error.hh>
#include <fall_n/Domain.hh>

namespace fall_n::xfem {

/// DOF layout of an enriched node: the displacement u, then one enriched vector a_p per plane.
///
/// A node enriched for planes 0, 1, … carries q_I = [u_x, u_y, u_z, a1_x, a1_y, a1_z, a2_x, …]
/// in 3D, so plane p occupies the DOFs Dim·(1 + p) to Dim·(2 + p) − 1. The constants describe the
/// single-plane layout (plane 0). The overloads with a plane index serve the elements with
/// several planes, xfem::Continuum among them.
///
/// \tparam Dim  spatial dimension
template <std::size_t Dim>
struct DofLayout {
    /// Standard displacement DOFs per node, Dim.
    static constexpr std::size_t ndof = Dim;
    /// Node index of the first enriched DOF of plane 0, Dim.
    static constexpr std::size_t enriched_offset = Dim;
    /// Enriched DOFs per plane, Dim.
    static constexpr std::size_t enriched_dofs = Dim;
    /// DOFs of a node enriched for one plane, 2·Dim.
    static constexpr std::size_t total_dofs = 2 * Dim;
};

/// Node DOF index Dim + c of the enriched component c of plane 0.
///
/// \param displacement_component  c, 0 ≤ c < Dim (not checked)
template <std::size_t Dim>
[[nodiscard]] constexpr std::size_t
shifted_heaviside_enriched_component(std::size_t displacement_component)
{
    return DofLayout<Dim>::enriched_offset +
           displacement_component;
}

/// Node DOF index Dim·(1 + p) + c of the enriched component c of plane p.
///
/// \param plane_index             p, position of the plane in its element
/// \param displacement_component  c, 0 ≤ c < Dim (not checked)
template <std::size_t Dim>
[[nodiscard]] constexpr std::size_t shifted_heaviside_enriched_component(
    std::size_t plane_index,
    std::size_t displacement_component)
{
    return DofLayout<Dim>::ndof +
           plane_index * DofLayout<Dim>::enriched_dofs +
           displacement_component;
}

/// DOFs Dim·(1 + plane_count) of a node enriched for `plane_count` planes.
template <std::size_t Dim>
[[nodiscard]] constexpr std::size_t
shifted_heaviside_total_dofs(std::size_t plane_count)
{
    return DofLayout<Dim>::ndof +
           plane_count * DofLayout<Dim>::enriched_dofs;
}

/// True when the node has at least the 2·Dim DOFs of the single-plane layout.
///
/// The test counts DOFs only. It does not tell which plane enriches the node.
template <std::size_t Dim>
[[nodiscard]] constexpr bool
is_enriched(const Node<Dim>& node) noexcept
{
    return node.num_dofs() >= DofLayout<Dim>::total_dofs;
}

/// Raises every masked node to the 2·Dim DOFs of the single-plane layout.
///
/// A masked node that already has 2·Dim DOFs or more keeps its count. Call it after the
/// elements have declared their standard DOFs.
///
/// \tparam EnrichedMask  sized range indexed by node id whose entries convert to bool, such as
///                       the std::vector<bool> of mark_enriched
/// \param domain         domain whose nodes are raised
/// \param enriched_mask  one flag per node of `domain`
/// \return number of masked nodes, whether or not their DOF count changed
/// \pre every masked node has its Dim standard DOFs (checked)
/// \throws fall_n::Error of kind usage when the mask size differs from domain.num_nodes()
/// \throws fall_n::Error of kind usage when a masked node has fewer than Dim DOFs
template <std::size_t Dim, typename EnrichedMask>
std::size_t enrich(
    Domain<Dim>& domain,
    const EnrichedMask& enriched_mask)
{
    if (enriched_mask.size() != domain.num_nodes()) {
        throw Error{ErrorKind::usage,
            "fall_n::xfem::enrich: enriched-node mask size does not match the domain node count."};
    }

    std::size_t enriched_count = 0;
    for (std::size_t node_id = 0; node_id < domain.num_nodes(); ++node_id) {
        if (!static_cast<bool>(enriched_mask[node_id])) {
            continue;
        }

        auto& node = domain.node(node_id);
        if (node.num_dofs() < DofLayout<Dim>::ndof) {
            throw Error{ErrorKind::usage,
                "fall_n::xfem::enrich: XFEM enrichment must be applied after standard element DOFs "
                "are declared."};
        }
        if (node.num_dofs() < DofLayout<Dim>::total_dofs) {
            node.set_num_dof(DofLayout<Dim>::total_dofs);
        }
        ++enriched_count;
    }
    return enriched_count;
}

/// Index in the local vector of one DOF of a DMPlex point, or −1 when the point lacks it.
///
/// The second argument is the DMPlex point of the node. The result is −1 when `component` is
/// not below the DOF count of the point or when the point has no local storage.
///
/// \param local_section  local PetscSection of the DM
/// \param component      DOF index within the point
[[nodiscard]] inline PetscInt petsc_local_dof_index(
    PetscSection local_section,
    PetscInt sieve_point,
    PetscInt component) noexcept
{
    PetscInt local_dof = 0;
    PetscSectionGetDof(local_section, sieve_point, &local_dof);
    if (component < 0 || component >= local_dof) {
        return -1;
    }

    PetscInt local_offset = 0;
    PetscSectionGetOffset(local_section, sieve_point, &local_offset);
    if (local_offset < 0) {
        return -1;
    }
    return local_offset + component;
}

/// Global index of one DOF of a DMPlex point, or a negative value when it has none.
///
/// The local index of petsc_local_dof_index goes through the local-to-global map of the DM.
/// That map gives a negative index to a DOF that is not part of the global system, such as a
/// constrained one, so callers skip negative results.
///
/// \param local_section    local PetscSection of the DM
/// \param local_to_global  local-to-global map of the DM
/// \param component        DOF index within the point
[[nodiscard]] inline PetscInt petsc_global_dof_index(
    PetscSection local_section,
    ISLocalToGlobalMapping local_to_global,
    PetscInt sieve_point,
    PetscInt component) noexcept
{
    const PetscInt local_index =
        petsc_local_dof_index(local_section, sieve_point, component);
    if (local_index < 0) {
        return -1;
    }

    PetscInt global_index = -1;
    ISLocalToGlobalMappingApply(
        local_to_global, 1, &local_index, &global_index);
    return global_index;
}

} // namespace fall_n::xfem
