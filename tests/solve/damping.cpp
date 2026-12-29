// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Rayleigh damping C = a_0 M + a_1 K when K holds a coupling that M does not hold.
//
// A chain of four unknowns has a tridiagonal M. Its K has the same entries and those of a
// spring between the two ends, as a tie of two bodies writes. C comes from the pattern of M,
// as the matrix of a model does. Each entry of C is compared with the closed form.

#include "doctest.h"

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/solve/Damping.hh>

#include <petsc.h>

#include <algorithm>
#include <utility>

using fall_n::petsc::OwnedMat;

namespace {

constexpr PetscInt num_dofs = 4;

// Tridiagonal matrix with `diagonal` and `side`, open to entries outside its pattern.
OwnedMat chain(double diagonal, double side)
{
    OwnedMat out;
    FALL_N_PETSC_CHECK(MatCreateSeqAIJ(PETSC_COMM_SELF, num_dofs, num_dofs, 3, nullptr, out.ptr()));
    FALL_N_PETSC_CHECK(MatSetOption(out, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
    for (PetscInt i = 0; i < num_dofs; ++i) {
        for (PetscInt j = std::max(0, i - 1); j <= std::min(num_dofs - 1, i + 1); ++j) {
            FALL_N_PETSC_CHECK(MatSetValue(out, i, j, i == j ? diagonal + i : side, INSERT_VALUES));
        }
    }
    FALL_N_PETSC_CHECK(MatAssemblyBegin(out, MAT_FINAL_ASSEMBLY));
    FALL_N_PETSC_CHECK(MatAssemblyEnd(out, MAT_FINAL_ASSEMBLY));
    return out;
}

double entry(Mat A, PetscInt i, PetscInt j)
{
    PetscScalar value = 0.0;
    FALL_N_PETSC_CHECK(MatGetValues(A, 1, &i, 1, &j, &value));
    return value;
}

} // namespace

TEST_CASE("Rayleigh damping of a stiffness with a coupling outside the pattern of the mass")
{
    const OwnedMat M = chain(2.0, 0.5);
    const OwnedMat K = chain(100.0, -40.0);
    for (const auto& [i, j] : {std::pair{0, 3}, std::pair{3, 0}}) {
        FALL_N_PETSC_CHECK(MatSetValue(K, i, j, -7.0, ADD_VALUES));
    }
    FALL_N_PETSC_CHECK(MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY));
    FALL_N_PETSC_CHECK(MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY));

    const OwnedMat C = chain(0.0, 0.0);
    const fall_n::solve::Rayleigh rayleigh{.alpha_M = 3.0, .beta_K = 0.01};
    rayleigh(M, K, C);

    for (PetscInt i = 0; i < num_dofs; ++i) {
        for (PetscInt j = 0; j < num_dofs; ++j) {
            CAPTURE(i);
            CAPTURE(j);
            CHECK(entry(C, i, j) ==
                  doctest::Approx(3.0 * entry(M, i, j) + 0.01 * entry(K, i, j)).epsilon(1e-14));
        }
    }
}
