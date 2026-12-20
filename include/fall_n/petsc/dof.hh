// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::local_dof` and `petsc::global_dof`, the local and global indices of one DOF of a point
/// of a DMPlex.

#include <petscis.h>
#include <petscsection.h>

namespace fall_n::petsc {

/// Local index of one component of the DOFs of a DMPlex point in a local vector.
///
/// \param local_section Local section of the DM.
/// \param sieve_point   Point of the DMPlex.
/// \param component     Component of the point, from 0 to its number of DOFs − 1.
/// \return Offset of the point plus the component, or −1 when the component is out of range,
///         the point has no local storage or the section cannot be read (a PETSc call fails).
inline PetscInt local_dof(PetscSection local_section, PetscInt sieve_point, int component) noexcept
{
    PetscInt num_dofs = 0;
    if (PetscSectionGetDof(local_section, sieve_point, &num_dofs) != PETSC_SUCCESS) {
        return -1;
    }
    if (component < 0 || component >= num_dofs) {
        return -1;
    }

    PetscInt local_offset = 0;
    if (PetscSectionGetOffset(local_section, sieve_point, &local_offset) != PETSC_SUCCESS) {
        return -1;
    }
    if (local_offset < 0) {
        return -1;
    }

    return local_offset + component;
}

/// Global index of one component of the DOFs of a DMPlex point, through the local-to-global map.
///
/// The local-to-global map of a DMPlex gives a negative value for a constrained component,
/// which the global vector does not hold. Callers test the result for a negative value, not
/// for −1 alone.
///
/// \param local_section   Local section of the DM.
/// \param local_to_global Local-to-global map of the DM.
/// \param sieve_point     Point of the DMPlex.
/// \param component       Component of the point.
/// \return The global index; −1 when local_dof gives −1 or the map cannot be applied (a PETSc
///         call fails), and a negative value when the component is constrained.
inline PetscInt global_dof(PetscSection local_section,
                           ISLocalToGlobalMapping local_to_global,
                           PetscInt sieve_point,
                           int component) noexcept
{
    const PetscInt local_index = local_dof(local_section, sieve_point, component);
    if (local_index < 0) {
        return -1;
    }

    PetscInt global_index = -1;
    if (ISLocalToGlobalMappingApply(local_to_global, 1, &local_index, &global_index) !=
        PETSC_SUCCESS) {
        return -1;
    }
    return global_index;
}

} // namespace fall_n::petsc
