// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests petsc::detail::FieldPair, the two DOF fields that a model keeps for its accepted and its
// trial displacement: an exchange makes the front field hold what the back one held, copies
// nothing, keeps both handles, and leaves no stale cached norm behind.

#include <concepts>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/detail/FieldPair.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace petsc = fall_n::petsc;
using petsc::detail::FieldPair;

constexpr PetscInt size = 5;

/// A sequential vector of five entries, as the layout of the pair.
petsc::OwnedDofField layout()
{
    Vec raw = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, size, &raw) == PETSC_SUCCESS);
    return petsc::OwnedDofField{raw};
}

double entry(Vec v, PetscInt i)
{
    PetscScalar value = 0.0;
    REQUIRE(VecGetValues(v, 1, &i, &value) == PETSC_SUCCESS);
    return static_cast<double>(value);
}

double norm(Vec v)
{
    PetscReal value = 0.0;
    REQUIRE(VecNorm(v, NORM_2, &value) == PETSC_SUCCESS);
    return static_cast<double>(value);
}

/// The address of the entries of a vector.
const PetscScalar* entries(Vec v)
{
    // VecRestoreArrayRead sets the pointer it is given to null: keep a copy of the address.
    const PetscScalar* taken = nullptr;
    REQUIRE(VecGetArrayRead(v, &taken) == PETSC_SUCCESS);
    const PetscScalar* const kept = taken;
    REQUIRE(VecRestoreArrayRead(v, &taken) == PETSC_SUCCESS);
    return kept;
}

} // namespace

static_assert(std::movable<FieldPair> && !std::copyable<FieldPair>);

TEST_CASE("an exchange makes the front field hold the back one and copies nothing")
{
    const auto shape = layout();
    FieldPair pair{shape};
    REQUIRE(pair.exchanges_arrays());
    const petsc::DofField front = pair.front();
    const petsc::DofField back = pair.back();
    CHECK(norm(front) == 0.0);
    CHECK(norm(back) == 0.0);

    REQUIRE(VecSet(front, 1.0) == PETSC_SUCCESS);
    REQUIRE(VecSet(back, 3.0) == PETSC_SUCCESS);
    // The norms are in the cache of PETSc before the exchange.
    const double front_norm = norm(front);
    const double back_norm = norm(back);
    const PetscScalar* front_memory = entries(front);
    const PetscScalar* back_memory = entries(back);

    pair.exchange();
    // The handles are the same two vectors, and each shows the entries of the other.
    CHECK(pair.front().get() == front.get());
    CHECK(pair.back().get() == back.get());
    CHECK(entry(front, 2) == 3.0);
    CHECK(entry(back, 2) == 1.0);
    // The memory changed hands: nothing was copied.
    CHECK(entries(front) == back_memory);
    CHECK(entries(back) == front_memory);
    // The cached norms do not survive the exchange.
    CHECK(norm(front) == back_norm);
    CHECK(norm(back) == front_norm);

    // What is written in the back field afterward does not show in the front one.
    REQUIRE(VecSet(back, 9.0) == PETSC_SUCCESS);
    CHECK(entry(front, 0) == 3.0);

    // The exchange repeats without limit.
    for (int k = 0; k < 7; ++k) {
        REQUIRE(VecSet(back, 10.0 + k) == PETSC_SUCCESS);
        pair.exchange();
        CHECK(entry(front, 4) == 10.0 + k);
        CHECK(pair.front().get() == front.get());
    }
}

TEST_CASE("a pair moves with the state of its exchange and is destroyed in either state")
{
    const auto shape = layout();
    FieldPair first{shape};
    REQUIRE(VecSet(first.back(), 4.0) == PETSC_SUCCESS);
    first.exchange();
    const Vec front = first.front().get();

    FieldPair second{std::move(first)};
    CHECK(second.front().get() == front);
    CHECK(entry(second.front(), 1) == 4.0);
    // The moved pair still exchanges from the state it arrived in.
    REQUIRE(VecSet(second.back(), 6.0) == PETSC_SUCCESS);
    second.exchange();
    CHECK(entry(second.front(), 1) == 6.0);

    FieldPair third;
    third = std::move(second);
    CHECK(entry(third.front(), 1) == 6.0);
    REQUIRE(VecSet(third.back(), 8.0) == PETSC_SUCCESS);
    third.exchange();
    CHECK(entry(third.front(), 1) == 8.0);
    // third leaves the scope with its arrays crossed: the destructor returns each to its vector.
}
