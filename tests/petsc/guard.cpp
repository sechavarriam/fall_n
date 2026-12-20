// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Exceptions raised inside PETSc callbacks reach the caller as the original exception.
//
// petsc::guard keeps an exception thrown by a callback body and returns an error code, so
// PETSc unwinds through its own C frames. FALL_N_PETSC_CHECK around the solver call then
// raises the original exception. parallel_for carries an exception out of an OpenMP loop.
// The SNES overloads of the guard turn fall_n::DomainError into a SNES domain error, which
// the solver survives.

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>

#include <petscsnes.h>

#include "doctest.h"

#include <fall_n/petsc/check.hh>
#include <fall_n/Error.hh>
#include <fall_n/util/parallel_for.hh>

namespace {

double first_entry(Vec x)
{
    const PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(x, &values));
    const double value = PetscRealPart(values[0]);
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(x, &values));
    return value;
}

// R(x) = ln x, defined for x > 0. Newton from x = 3 steps to 3 - 3 ln 3 < 0, which the
// residual reports as outside its domain.
struct LogResidual {
    int domain_errors = 0;
};

PetscErrorCode log_residual(SNES snes, Vec x, Vec r, void* ctx)
{
    return fall_n::petsc::guard(snes, [&] {
        auto& state = *static_cast<LogResidual*>(ctx);
        const double x0 = first_entry(x);
        if (!(x0 > 0.0)) {
            ++state.domain_errors;
            throw fall_n::DomainError("logarithm of a non-positive number");
        }
        FALL_N_PETSC_CHECK(VecSetValue(r, 0, std::log(x0), INSERT_VALUES));
        FALL_N_PETSC_CHECK(VecAssemblyBegin(r));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(r));
    });
}

PetscErrorCode log_jacobian(SNES snes, Vec x, Mat J, Mat P, void*)
{
    return fall_n::petsc::guard(snes, J, P, [&] {
        FALL_N_PETSC_CHECK(MatSetValue(J, 0, 0, 1.0 / first_entry(x), INSERT_VALUES));
        FALL_N_PETSC_CHECK(MatAssemblyBegin(J, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(J, MAT_FINAL_ASSEMBLY));
    });
}

// A tangent that is never defined.
PetscErrorCode undefined_jacobian(SNES snes, Vec, Mat J, Mat P, void*)
{
    return fall_n::petsc::guard(
        snes, J, P, [] { throw fall_n::DomainError("tangent outside the law's domain"); });
}

// One unknown, Newton with the backtracking line search.
struct ScalarSnes {
    Vec x = nullptr;
    Vec r = nullptr;
    Mat J = nullptr;
    SNES snes = nullptr;

    ScalarSnes()
    {
        FALL_N_PETSC_CHECK(VecCreateSeq(PETSC_COMM_SELF, 1, &x));
        FALL_N_PETSC_CHECK(VecDuplicate(x, &r));
        FALL_N_PETSC_CHECK(MatCreateSeqDense(PETSC_COMM_SELF, 1, 1, nullptr, &J));
        FALL_N_PETSC_CHECK(SNESCreate(PETSC_COMM_SELF, &snes));
        FALL_N_PETSC_CHECK(SNESSetType(snes, SNESNEWTONLS));
        SNESLineSearch line_search = nullptr;
        FALL_N_PETSC_CHECK(SNESGetLineSearch(snes, &line_search));
        FALL_N_PETSC_CHECK(SNESLineSearchSetType(line_search, SNESLINESEARCHBT));
    }
    ~ScalarSnes()
    {
        SNESDestroy(&snes);
        MatDestroy(&J);
        VecDestroy(&r);
        VecDestroy(&x);
    }
    ScalarSnes(const ScalarSnes&) = delete;
    ScalarSnes& operator=(const ScalarSnes&) = delete;

    [[nodiscard]] SNESConvergedReason reason() const
    {
        SNESConvergedReason out = SNES_CONVERGED_ITERATING;
        FALL_N_PETSC_CHECK(SNESGetConvergedReason(snes, &out));
        return out;
    }
};

struct ThrowingResidual {
    int calls = 0;
};

// R(x) = x - 1, except that the first evaluation throws.
PetscErrorCode residual(SNES, Vec x, Vec r, void* ctx)
{
    return fall_n::petsc::guard([&] {
        auto& state = *static_cast<ThrowingResidual*>(ctx);
        if (state.calls++ == 0)
            throw std::domain_error("state outside the law's domain");
        FALL_N_PETSC_CHECK(VecCopy(x, r));
        FALL_N_PETSC_CHECK(VecShift(r, -1.0));
    });
}

PetscErrorCode jacobian(SNES, Vec, Mat J, Mat, void*)
{
    return fall_n::petsc::guard([&] {
        FALL_N_PETSC_CHECK(MatSetValue(J, 0, 0, 1.0, INSERT_VALUES));
        FALL_N_PETSC_CHECK(MatAssemblyBegin(J, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(J, MAT_FINAL_ASSEMBLY));
    });
}

} // namespace

TEST_CASE("guard returns success and keeps nothing when the body returns")
{
    int runs = 0;
    CHECK(fall_n::petsc::guard([&] { ++runs; }) == PETSC_SUCCESS);
    CHECK(runs == 1);
    CHECK_NOTHROW(fall_n::petsc::rethrow_pending());
}

TEST_CASE("guard keeps the exception and rethrow_pending raises it once")
{
    const PetscErrorCode code =
        fall_n::petsc::guard([] { throw std::invalid_argument("negative strain rate"); });
    CHECK(code == PETSC_ERR_LIB);
    CHECK_THROWS_WITH_AS(fall_n::petsc::rethrow_pending(), "negative strain rate",
                         std::invalid_argument);
    CHECK_NOTHROW(fall_n::petsc::rethrow_pending());
}

TEST_CASE("FALL_N_PETSC_CHECK throws PetscError when no callback failed")
{
    CHECK_THROWS_AS(FALL_N_PETSC_CHECK(PETSC_ERR_ARG_OUTOFRANGE), fall_n::petsc::Error);
}

TEST_CASE("an exception in a SNES residual reaches the caller of SNESSolve")
{
    ThrowingResidual state;
    Vec x = nullptr, r = nullptr;
    Mat J = nullptr;
    SNES snes = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, 1, &x) == PETSC_SUCCESS);
    REQUIRE(VecDuplicate(x, &r) == PETSC_SUCCESS);
    REQUIRE(MatCreateSeqDense(PETSC_COMM_SELF, 1, 1, nullptr, &J) == PETSC_SUCCESS);
    REQUIRE(SNESCreate(PETSC_COMM_SELF, &snes) == PETSC_SUCCESS);
    REQUIRE(SNESSetFunction(snes, r, residual, &state) == PETSC_SUCCESS);
    REQUIRE(SNESSetJacobian(snes, J, J, jacobian, nullptr) == PETSC_SUCCESS);
    REQUIRE(SNESSetFromOptions(snes) == PETSC_SUCCESS);
    REQUIRE(VecSet(x, 0.0) == PETSC_SUCCESS);

    // PETSc prints a traceback when an error code travels up; this case expects one.
    REQUIRE(PetscPushErrorHandler(PetscReturnErrorHandler, nullptr) == PETSC_SUCCESS);
    CHECK_THROWS_WITH_AS(FALL_N_PETSC_CHECK(SNESSolve(snes, nullptr, x)),
                         "state outside the law's domain", std::domain_error);
    REQUIRE(PetscPopErrorHandler() == PETSC_SUCCESS);
    CHECK(state.calls == 1);
    CHECK_NOTHROW(fall_n::petsc::rethrow_pending());

    // PETSc does not promise usable objects after an error, so the solver is only destroyed.
    SNESDestroy(&snes);
    MatDestroy(&J);
    VecDestroy(&r);
    VecDestroy(&x);
}

TEST_CASE("parallel_for runs every iteration and raises the exception of one")
{
    std::atomic<int> runs{0};
    CHECK_THROWS_WITH_AS(fall_n::util::parallel_for(64,
                                                    [&](std::size_t i) {
                                                        ++runs;
                                                        if (i == 17)
                                                            throw std::runtime_error("element 17");
                                                    }),
                         "element 17", std::runtime_error);
    CHECK(runs == 64);

    std::atomic<int> sum{0};
    CHECK_NOTHROW(
        fall_n::util::parallel_for(10, [&](std::size_t i) { sum += static_cast<int>(i); }));
    CHECK(sum == 45);
}

TEST_CASE("a residual outside its domain makes the line search shorten the step")
{
    ScalarSnes s;
    LogResidual state;
    REQUIRE(SNESSetFunction(s.snes, s.r, log_residual, &state) == PETSC_SUCCESS);
    REQUIRE(SNESSetJacobian(s.snes, s.J, s.J, log_jacobian, nullptr) == PETSC_SUCCESS);
    REQUIRE(VecSet(s.x, 3.0) == PETSC_SUCCESS);

    CHECK_NOTHROW(FALL_N_PETSC_CHECK(SNESSolve(s.snes, nullptr, s.x)));

    // The full Newton step left the domain; the shortened steps reached the root.
    CHECK(state.domain_errors >= 1);
    CHECK(s.reason() > 0);
    CHECK(std::abs(first_entry(s.x) - 1.0) < 1.0e-7);
    CHECK_NOTHROW(fall_n::petsc::rethrow_pending());
}

TEST_CASE("a tangent outside its domain stops SNES without an exception")
{
    ScalarSnes s;
    LogResidual state;
    REQUIRE(SNESSetFunction(s.snes, s.r, log_residual, &state) == PETSC_SUCCESS);
    REQUIRE(SNESSetJacobian(s.snes, s.J, s.J, undefined_jacobian, nullptr) == PETSC_SUCCESS);
    REQUIRE(VecSet(s.x, 3.0) == PETSC_SUCCESS);

    CHECK_NOTHROW(FALL_N_PETSC_CHECK(SNESSolve(s.snes, nullptr, s.x)));

    // The solve ends as a divergence the analyses cut back on, and the
    // solver is usable again.
    CHECK(s.reason() == SNES_DIVERGED_JACOBIAN_DOMAIN);
    CHECK_NOTHROW(fall_n::petsc::rethrow_pending());
    REQUIRE(SNESSetJacobian(s.snes, s.J, s.J, log_jacobian, nullptr) == PETSC_SUCCESS);
    REQUIRE(VecSet(s.x, 3.0) == PETSC_SUCCESS);
    CHECK_NOTHROW(FALL_N_PETSC_CHECK(SNESSolve(s.snes, nullptr, s.x)));
    CHECK(s.reason() > 0);
}

TEST_CASE("a domain error without a SNES is kept and raised again")
{
    // The residual evaluated directly from C++ (evaluate_residual_at) has no
    // SNES to report to: the caller receives the DomainError.
    CHECK(fall_n::petsc::guard(SNES{nullptr}, [] {
              throw fall_n::DomainError("strain outside the law's domain");
          }) == PETSC_ERR_LIB);
    CHECK_THROWS_AS(fall_n::petsc::rethrow_pending(), fall_n::DomainError);

    // Other exceptions are kept by the SNES overloads as by guard(body).
    ScalarSnes s;
    CHECK(fall_n::petsc::guard(s.snes, [] { throw std::runtime_error("broken input"); }) ==
          PETSC_ERR_LIB);
    CHECK_THROWS_AS(fall_n::petsc::rethrow_pending(), std::runtime_error);
}
