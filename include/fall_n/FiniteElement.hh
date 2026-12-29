// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The concept fall_n::FiniteElement: what Model requires of an element type. A finite element
/// is a residual term (elem::ResidualTerm: linear and tangent assembly into PETSc objects
/// [PETScUsersManual2026], and the commit and revert of the material state) bound to a mesh
/// cell, with its topology queries and the declaration of the degrees of freedom of its nodes.

#include <concepts>
#include <cstddef>
#include <utility>

#include <petsc.h>

#include <fall_n/DofMap.hh>
#include <fall_n/elem/Term.hh>

namespace fall_n {

/// Element protocol of the global assembly and of the nonlinear solution: a residual term
/// bound to a mesh cell.
///
/// Model calls declare_dofs(map) on every element, where the element declares the fields that it
/// uses on its nodes (DofMap::declare). A node that several elements share carries the union of
/// their fields. Model then numbers the unknowns and calls index_dofs(map), where the element
/// reads the local indices of its own (DofMap::dofs). An element keeps those indices and never
/// the map. The five operations of elem::ResidualTerm do the rest: Model calls
/// add_K in linear assembly, add_internal_force and add_K_T when an analysis asks for the
/// residual and the Jacobian, commit after a converged step and revert after a rejected one
/// [PETScUsersManual2026]. The vectors are local vectors of the DM of the model, with the
/// prescribed values included in u. The element adds its contribution into f and K
/// (ADD_VALUES) and does not assemble them.
///
/// The kinematic operators (B, N), the material points and the output stay out of the
/// protocol: each element type defines its own. Optional capabilities (local-vector assembly,
/// mass, output) are the concepts of elem/capabilities.hh, tested where they are used.
///
/// \tparam E  element type; in the requirements e is a mutable element, ce a const one and map
///            the DofMap of the model
template <typename E>
concept FiniteElement = elem::ResidualTerm<E> && requires(E e, E const ce, DofMap& map) {
    // Number of nodes, number of integration points, and the DMPlex point of the cell.
    { ce.num_nodes() } -> std::convertible_to<std::size_t>;
    { ce.num_points() } -> std::convertible_to<std::size_t>;
    { ce.plex_id() } -> std::convertible_to<PetscInt>;

    // Declares the fields of the element on its nodes, and reads the indices of its unknowns
    // once the model has numbered them.
    e.declare_dofs(map);
    e.index_dofs(std::as_const(map));
};

} // namespace fall_n
