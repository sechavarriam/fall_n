// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::ignore_dm`, which keeps a DM attached to a KSP but stops the KSP from using it
/// to build the operator, the right-hand side and the initial guess.
#include <petscksp.h>
#include <petscversion.h>

namespace fall_n::petsc {

/// Stops a KSP from building its operator, right-hand side and initial guess from its DM.
///
/// The DM stays attached to the KSP. Only its use for these three roles is switched off,
/// so the caller supplies the operator with `KSPSetOperators` and the vectors to
/// `KSPSolve`, as the linear analysis does. From PETSc 3.25 on, the three roles are
/// switched off one by one with `KSPSetDMActive(ksp, KSP_DMACTIVE_*, PETSC_FALSE)`.
/// Before 3.25, the single call `KSPSetDMActive(ksp, PETSC_FALSE)` switches off the use
/// of the DM.
///
/// \param ksp Solver to configure. Not owned.
/// \return PETSC_SUCCESS, or the first error code that `KSPSetDMActive` returns.
inline PetscErrorCode ignore_dm(KSP ksp)
{
#if defined(PETSC_VERSION_GE) && PETSC_VERSION_GE(3, 25, 0)
    PetscErrorCode ierr = PETSC_SUCCESS;
    ierr = KSPSetDMActive(ksp, KSP_DMACTIVE_OPERATOR, PETSC_FALSE);
    if (ierr != PETSC_SUCCESS)
        return ierr;
    ierr = KSPSetDMActive(ksp, KSP_DMACTIVE_RHS, PETSC_FALSE);
    if (ierr != PETSC_SUCCESS)
        return ierr;
    return KSPSetDMActive(ksp, KSP_DMACTIVE_INITIAL_GUESS, PETSC_FALSE);
#else
    return KSPSetDMActive(ksp, PETSC_FALSE);
#endif
}

} // namespace fall_n::petsc
