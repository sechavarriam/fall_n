// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// `petsc::ignore_dm`, which keeps a DM attached to a KSP but stops the KSP from using it
/// to build the operator, the right-hand side and the initial guess, and
/// `petsc::set_factorization`, a direct solver for any number of ranks.
#include <petscksp.h>
#include <petscversion.h>

#include <fall_n/util/log.hh>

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

/// Sets a preconditioner to a direct factorization that works on its number of ranks.
///
/// On one rank it is the factorization `type` of PETSc. On several ranks that one does not
/// exist, and the call selects MUMPS when PETSc was built with it. Without MUMPS it selects
/// PCREDUNDANT: every rank gathers the whole matrix and factors it [PETScUsersManual2026]. The
/// solution is that of a direct solver, and neither the time nor the memory of the factorization
/// decreases with the ranks. The first time that it happens the call logs one message of
/// util::Level::info on rank 0.
///
/// The options of the user, read after the call, still replace the choice.
///
/// \param pc    preconditioner to configure. Not owned.
/// \param type  PCLU or PCCHOLESKY
/// \return PETSC_SUCCESS, or the first error code of PETSc.
inline PetscErrorCode set_factorization(PC pc, PCType type = PCLU)
{
    PetscFunctionBeginUser;
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(pc));
    PetscMPIInt num_ranks = 1;
    PetscCallMPI(MPI_Comm_size(comm, &num_ranks));
    if (num_ranks == 1) {
        PetscCall(PCSetType(pc, type));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscBool is_cholesky = PETSC_FALSE;
    PetscCall(PetscStrcmp(type, PCCHOLESKY, &is_cholesky));
    const MatFactorType factor = is_cholesky ? MAT_FACTOR_CHOLESKY : MAT_FACTOR_LU;
    PetscBool has_package = PETSC_FALSE;
    PetscBool has_mumps = PETSC_FALSE;
    PetscCall(
        MatSolverTypeGet(MATSOLVERMUMPS, MATMPIAIJ, factor, &has_package, &has_mumps, nullptr));
    if (has_mumps) {
        PetscCall(PCSetType(pc, type));
        PetscCall(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscCall(PCSetType(pc, PCREDUNDANT));
    static bool is_logged = false;
    PetscMPIInt rank = 0;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    if (rank == 0 && !is_logged) {
        is_logged = true;
        util::info("petsc",
                   "PETSc has no MUMPS: each of the {} ranks factors the whole matrix "
                   "(PCREDUNDANT)",
                   num_ranks);
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace fall_n::petsc
