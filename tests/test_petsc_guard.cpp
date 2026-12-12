// Exceptions raised inside PETSc callbacks reach the caller as the original exception.
//
// petsc::guard keeps an exception thrown by a callback body and returns an error code, so
// PETSc unwinds through its own C frames. FALL_N_PETSC_CHECK around the solver call then
// raises the original exception. parallel_for carries an exception out of an OpenMP loop.

#include <atomic>
#include <stdexcept>
#include <string>

#include <petscsnes.h>

#include "doctest.h"

#include "src/petsc/check.hh"
#include "src/utils/parallel_for.hh"

namespace {

struct ThrowingResidual {
    int calls = 0;
};

// R(x) = x - 1, except that the first evaluation throws.
PetscErrorCode residual(SNES, Vec x, Vec r, void* ctx) {
    return petsc::guard([&] {
        auto& state = *static_cast<ThrowingResidual*>(ctx);
        if (state.calls++ == 0) throw std::domain_error("state outside the law's domain");
        FALL_N_PETSC_CHECK(VecCopy(x, r));
        FALL_N_PETSC_CHECK(VecShift(r, -1.0));
    });
}

PetscErrorCode jacobian(SNES, Vec, Mat J, Mat, void*) {
    return petsc::guard([&] {
        FALL_N_PETSC_CHECK(MatSetValue(J, 0, 0, 1.0, INSERT_VALUES));
        FALL_N_PETSC_CHECK(MatAssemblyBegin(J, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(J, MAT_FINAL_ASSEMBLY));
    });
}

}  // namespace

TEST_CASE("guard returns success and keeps nothing when the body returns") {
    int runs = 0;
    CHECK(petsc::guard([&] { ++runs; }) == PETSC_SUCCESS);
    CHECK(runs == 1);
    CHECK_NOTHROW(petsc::rethrow_pending());
}

TEST_CASE("guard keeps the exception and rethrow_pending raises it once") {
    const PetscErrorCode code =
        petsc::guard([] { throw std::invalid_argument("negative strain rate"); });
    CHECK(code == PETSC_ERR_LIB);
    CHECK_THROWS_WITH_AS(petsc::rethrow_pending(), "negative strain rate",
                         std::invalid_argument);
    CHECK_NOTHROW(petsc::rethrow_pending());
}

TEST_CASE("FALL_N_PETSC_CHECK throws PetscError when no callback failed") {
    CHECK_THROWS_AS(FALL_N_PETSC_CHECK(PETSC_ERR_ARG_OUTOFRANGE), petsc::PetscError);
}

TEST_CASE("an exception in a SNES residual reaches the caller of SNESSolve") {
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
    CHECK_NOTHROW(petsc::rethrow_pending());

    // PETSc does not promise usable objects after an error, so the solver is only destroyed.
    SNESDestroy(&snes);
    MatDestroy(&J);
    VecDestroy(&r);
    VecDestroy(&x);
}

TEST_CASE("parallel_for runs every iteration and raises the exception of one") {
    std::atomic<int> runs{0};
    CHECK_THROWS_WITH_AS(fall_n::parallel_for(64, [&](std::size_t i) {
                             ++runs;
                             if (i == 17) throw std::runtime_error("element 17");
                         }),
                         "element 17", std::runtime_error);
    CHECK(runs == 64);

    std::atomic<int> sum{0};
    CHECK_NOTHROW(fall_n::parallel_for(10, [&](std::size_t i) { sum += static_cast<int>(i); }));
    CHECK(sum == 45);
}
