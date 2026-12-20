// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The concept fall_n::FiniteElement: what Model and the analyses require of an element type.
/// Topology queries, the declaration of the degrees of freedom of the nodes, linear and
/// tangent assembly into PETSc objects [PETScUsersManual2026], and the commit and revert of
/// the material state.

#include <concepts>
#include <cstddef>
#include <petsc.h>

namespace fall_n {

/// Element protocol of the global assembly and of the nonlinear solution.
///
/// Model calls declare_dofs on every element before it lays out the PETSc section of the
/// degrees of freedom, and add_K in linear assembly. The nonlinear analyses call
/// add_internal_force and add_K_T in the residual and Jacobian callbacks of SNES, commit after
/// a converged step and revert after a rejected one [PETScUsersManual2026]. The vectors are
/// local vectors of the DM of the model, with the prescribed values included in u. The element
/// adds its contribution into f and K (ADD_VALUES) and does not assemble them.
///
/// The kinematic operators (B, N), the material points and the output stay out of the
/// protocol: each element type defines its own. Optional capabilities (local-vector assembly,
/// mass, output) are the concepts of elem/capabilities.hh, tested where they are used.
///
/// \tparam E  element type; in the requirements e is a mutable element and ce a const one
template <typename E>
concept FiniteElement = requires(E e, E const ce, Mat K, Vec u, Vec f) {
    // Number of nodes, number of integration points, and the DMPlex point of the cell.
    { ce.num_nodes() } -> std::convertible_to<std::size_t>;
    { ce.num_points() } -> std::convertible_to<std::size_t>;
    { ce.plex_id() } -> std::convertible_to<PetscInt>;

    // Sets the number of degrees of freedom of every node of the element.
    e.declare_dofs();

    // Adds the element stiffness K_e into K.
    e.add_K(K);

    // Adds the internal force at u into f and the tangent stiffness K_T at u into K; commits
    // the material state at the converged u; returns to the last committed state.
    e.add_internal_force(u, f);
    e.add_K_T(u, K);
    e.commit(u);
    e.revert();
};

} // namespace fall_n
