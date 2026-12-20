// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// petsc::Session starts PETSc, a nested session owns nothing, and the owning session
// finalizes PETSc when it ends. This executable has its own main, because the common test
// main would start PETSc first.

#include <fall_n/petsc/Session.hh>

#include <cstdio>

namespace {

int failures = 0;

void check(bool condition, const char* what)
{
    if (!condition) {
        std::printf("FAILED: %s\n", what);
        ++failures;
    }
}

} // namespace

int main()
{
    check(!fall_n::petsc::Session::running(), "PETSc is not running before the session");
    {
        fall_n::petsc::Session session;
        check(session.owns_petsc(), "the first session owns PETSc");
        check(fall_n::petsc::Session::running(), "PETSc runs inside the session");
        {
            fall_n::petsc::Session nested;
            check(!nested.owns_petsc(), "a nested session owns nothing");
        }
        check(fall_n::petsc::Session::running(), "PETSc still runs after the nested session");
    }
    check(!fall_n::petsc::Session::running(), "PETSc is finalized after the owning session");
    if (failures == 0) {
        std::printf("petsc::Session: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}
