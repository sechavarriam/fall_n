// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Common main for the doctest test executables.
//
// Built twice by CMake: plain, and with FALL_N_TEST_PETSC defined for tests that use PETSc.
// The PETSc flavour starts PETSc without command-line arguments, so the options database
// holds only what a test sets itself, and finalizes it after the run.
// A test that cannot run (missing optional data) calls fall_n::test::skip(), and the
// executable exits with code 77, which CTest reports as skipped.
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "skip.hh"

#ifdef FALL_N_TEST_PETSC
#include <petscsys.h>
#endif

int main(int argc, char** argv)
{
#ifdef FALL_N_TEST_PETSC
    if (PetscInitializeNoArguments() != PETSC_SUCCESS)
        return 1;
#endif
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    int status = context.run();
#ifdef FALL_N_TEST_PETSC
    if (PetscFinalize() != PETSC_SUCCESS && status == 0)
        status = 1;
#endif
    if (context.shouldExit())
        return status;
    if (status == 0 && fall_n::test::skipped())
        return 77;
    return status;
}
