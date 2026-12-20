// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Element matrices reach PETSc with their rows as rows.
//
// MatSetValuesLocal reads the value array row by row, while Eigen stores a matrix column
// by column. petsc::add_matrix copies the matrix in row order first, so a non-symmetric
// element matrix is added as itself and not as its transpose.

#include "doctest.h"

#include <array>
#include <vector>

#include <Eigen/Core>
#include <petscmat.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>

namespace {

PetscScalar entry(Mat A, PetscInt row, PetscInt col)
{
    PetscScalar value = 0.0;
    FALL_N_PETSC_CHECK(MatGetValues(A, 1, &row, 1, &col, &value));
    return value;
}

} // namespace

TEST_CASE("add_matrix adds a non-symmetric element matrix with its rows as rows")
{
    Mat A = nullptr;
    FALL_N_PETSC_CHECK(MatCreateSeqAIJ(PETSC_COMM_SELF, 3, 3, 3, nullptr, &A));
    const std::array<PetscInt, 3> ids{0, 1, 2};
    ISLocalToGlobalMapping map = nullptr;
    FALL_N_PETSC_CHECK(
        ISLocalToGlobalMappingCreate(PETSC_COMM_SELF, 1, 3, ids.data(), PETSC_COPY_VALUES, &map));
    FALL_N_PETSC_CHECK(MatSetLocalToGlobalMapping(A, map, map));

    // Column-major storage of K is 1, 3, 2, 4: a raw data() pointer would add Kᵀ.
    Eigen::Matrix2d K;
    // clang-format off: one matrix row per line
    K << 1.0, 2.0,
         3.0, 4.0;
    // clang-format on
    const std::vector<PetscInt> dofs{2, 0};
    FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(A, dofs, K));
    FALL_N_PETSC_CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    FALL_N_PETSC_CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

    CHECK(entry(A, 2, 2) == 1.0);
    CHECK(entry(A, 2, 0) == 2.0);
    CHECK(entry(A, 0, 2) == 3.0);
    CHECK(entry(A, 0, 0) == 4.0);
    CHECK(entry(A, 1, 1) == 0.0);

    FALL_N_PETSC_CHECK(ISLocalToGlobalMappingDestroy(&map));
    FALL_N_PETSC_CHECK(MatDestroy(&A));
}
