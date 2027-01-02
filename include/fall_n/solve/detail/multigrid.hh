// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// solve::detail::prepare_multigrid, which gives the algebraic multigrid of PETSc the rigid motions
/// of a problem. The analyses call it after they write a solver profile.

#include <vector>

#include <petscksp.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>

namespace fall_n::solve::detail {

/// Orthonormal basis of the span of some vectors, by Gram-Schmidt with two passes.
///
/// It normalizes the vectors in place and leaves out those that depend on the ones before them.
///
/// \param vectors  vectors of one layout, overwritten
/// \return borrowed handles of the vectors of the basis
inline std::vector<Vec> orthonormalize(std::vector<petsc::OwnedUnknowns>& vectors)
{
    constexpr double tol = 1.0e-8; // relative size of what is left of a dependent vector
    std::vector<Vec> basis;
    for (const auto& vector : vectors) {
        PetscReal before = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(vector, NORM_2, &before));
        for (int pass = 0; pass < 2; ++pass) {
            for (Vec known : basis) {
                PetscScalar dot = 0.0;
                FALL_N_PETSC_CHECK(VecDot(vector, known, &dot));
                FALL_N_PETSC_CHECK(VecAXPY(vector, -dot, known));
            }
        }
        PetscReal after = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(vector, NORM_2, &after));
        if (after > tol * before) {
            FALL_N_PETSC_CHECK(VecScale(vector, 1.0 / after));
            basis.push_back(vector);
        }
    }
    return basis;
}

/// Attaches the rigid motions of a problem to its matrix when the preconditioner is PCGAMG.
///
/// They are the near null space from which PCGAMG builds its coarse spaces
/// [PETScUsersManual2026]. The matrix also takes the block size of the motions. Any other
/// preconditioner, a problem that lists no motion (RigidMotionListing) and a matrix that has a
/// near null space already are left alone, so the call costs nothing with a factorization.
///
/// \param problem  problem of the matrix
/// \param ksp      linear solver, with its type and options written; not owned
/// \param K        matrix of the solver; not owned. A null handle does nothing
/// \throws petsc::Error when a PETSc call fails
template <typename P>
void prepare_multigrid(const P& problem, KSP ksp, Mat K)
{
    if constexpr (RigidMotionListing<P>) {
        if (K == nullptr) {
            return;
        }
        PC pc = nullptr;
        PetscBool is_gamg = PETSC_FALSE;
        FALL_N_PETSC_CHECK(KSPGetPC(ksp, &pc));
        FALL_N_PETSC_CHECK(
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCGAMG, &is_gamg));
        MatNullSpace space = nullptr;
        FALL_N_PETSC_CHECK(MatGetNearNullSpace(K, &space));
        if (is_gamg == PETSC_FALSE || space != nullptr) {
            return;
        }
        auto motions = problem.rigid_motions();
        const std::vector<Vec> basis = orthonormalize(motions);
        if (basis.empty()) {
            return;
        }
        PetscInt block = 1;
        PetscInt current = 1;
        FALL_N_PETSC_CHECK(VecGetBlockSize(basis.front(), &block));
        FALL_N_PETSC_CHECK(MatGetBlockSize(K, &current));
        if (block > 1 && current == 1) {
            FALL_N_PETSC_CHECK(MatSetBlockSize(K, block));
        }
        MPI_Comm comm = MPI_COMM_NULL;
        FALL_N_PETSC_CHECK(PetscObjectGetComm(reinterpret_cast<PetscObject>(K), &comm));
        FALL_N_PETSC_CHECK(MatNullSpaceCreate(
            comm, PETSC_FALSE, static_cast<PetscInt>(basis.size()), basis.data(), &space));
        FALL_N_PETSC_CHECK(MatSetNearNullSpace(K, space));
        FALL_N_PETSC_CHECK(MatNullSpaceDestroy(&space));
    }
}

} // namespace fall_n::solve::detail
