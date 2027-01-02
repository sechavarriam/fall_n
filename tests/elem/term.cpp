// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests elem::ResidualTerm and its type-erased handle elem::Term with a term of the user that
// has no mesh cell: a spring with a history between two entries of a vector. The handle forwards
// the five operations, a copy of it keeps a history of its own, and a term without a cell is
// not a finite element.

#include <array>
#include <type_traits>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace elem = fall_n::elem;

/// A spring of stiffness k between the entries 0 and 1 of a vector that relaxes at every commit:
/// its force is k times the stretch beyond the one of its last commit, which is its history.
struct Spring {
    double k{1.0};
    double committed{0.0};
    double trial{0.0};
    int commits{0};

    static double stretch(Vec u)
    {
        const std::array<PetscInt, 2> rows{0, 1};
        std::array<PetscScalar, 2> values{};
        REQUIRE(VecGetValues(u, 2, rows.data(), values.data()) == PETSC_SUCCESS);
        return values[1] - values[0];
    }
    void add_K(Mat K) const
    {
        const std::array<PetscInt, 2> rows{0, 1};
        const std::array<PetscScalar, 4> block{k, -k, -k, k};
        REQUIRE(MatSetValues(K, 2, rows.data(), 2, rows.data(), block.data(), ADD_VALUES) ==
                PETSC_SUCCESS);
    }
    void add_internal_force(fall_n::petsc::DofField u, fall_n::petsc::DofField f)
    {
        trial = stretch(u);
        const std::array<PetscInt, 2> rows{0, 1};
        const double n = k * (trial - committed);
        const std::array<PetscScalar, 2> force{-n, n};
        REQUIRE(VecSetValues(f, 2, rows.data(), force.data(), ADD_VALUES) == PETSC_SUCCESS);
    }
    void add_K_T(fall_n::petsc::DofField /*u*/, Mat K) const { add_K(K); }
    void commit(fall_n::petsc::DofField u)
    {
        committed = stretch(u);
        ++commits;
    }
    void revert() { trial = committed; }
};

/// A type with no operation of a term.
struct Bare {};

/// A term that cannot be copied.
struct Pinned {
    Pinned() = default;
    Pinned(const Pinned&) = delete;
    void add_K(Mat) {}
    void add_internal_force(fall_n::petsc::DofField, fall_n::petsc::DofField) {}
    void add_K_T(fall_n::petsc::DofField, Mat) {}
    void commit(fall_n::petsc::DofField) {}
    void revert() {}
};

static_assert(elem::ResidualTerm<Spring>);
static_assert(elem::ResidualTerm<elem::Term>);
static_assert(elem::ResidualTerm<Pinned>);
static_assert(!elem::ResidualTerm<Bare>);
static_assert(!elem::ResidualTerm<int>);

// A term without a cell is no finite element.
static_assert(!fall_n::FiniteElement<Spring>);
static_assert(!fall_n::FiniteElement<elem::Term>);

// The handle is built from a term explicitly, and only from one that can be copied.
static_assert(std::is_constructible_v<elem::Term, Spring>);
static_assert(!std::is_convertible_v<Spring, elem::Term>);
static_assert(!std::is_constructible_v<elem::Term, Pinned>);
static_assert(!std::is_constructible_v<elem::Term, Bare>);
static_assert(std::is_copy_constructible_v<elem::Term>);
static_assert(std::is_nothrow_move_constructible_v<elem::Term>);

/// A vector of two entries with the given values.
fall_n::petsc::OwnedDofField pair(double first, double second)
{
    Vec raw = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, 2, &raw) == PETSC_SUCCESS);
    fall_n::petsc::OwnedDofField v{raw};
    REQUIRE(VecSetValue(v.get(), 0, first, INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecSetValue(v.get(), 1, second, INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyBegin(v.get()) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(v.get()) == PETSC_SUCCESS);
    return v;
}

double entry(Vec v, PetscInt i)
{
    PetscScalar value = 0.0;
    REQUIRE(VecGetValues(v, 1, &i, &value) == PETSC_SUCCESS);
    return value;
}

} // namespace

TEST_CASE("a term handle forwards the five operations of the term it holds")
{
    elem::Term term{Spring{.k = 4.0}};
    const auto u = pair(0.25, 1.0);

    // The internal force adds into the vector: twice the call, twice the force.
    auto f = pair(0.0, 0.0);
    term.add_internal_force(u, f);
    REQUIRE(VecAssemblyBegin(f.get()) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(f.get()) == PETSC_SUCCESS);
    CHECK(entry(f.get(), 0) == -3.0);
    CHECK(entry(f.get(), 1) == 3.0);
    term.add_internal_force(u, f);
    REQUIRE(VecAssemblyBegin(f.get()) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(f.get()) == PETSC_SUCCESS);
    CHECK(entry(f.get(), 1) == 6.0);

    // The linear and the tangent stiffness add into the matrix.
    Mat raw = nullptr;
    REQUIRE(MatCreateSeqDense(PETSC_COMM_SELF, 2, 2, nullptr, &raw) == PETSC_SUCCESS);
    const fall_n::petsc::OwnedMat K{raw};
    term.add_K(K.get());
    term.add_K_T(u, K.get());
    REQUIRE(MatAssemblyBegin(K.get(), MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    REQUIRE(MatAssemblyEnd(K.get(), MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    PetscScalar diagonal = 0.0, off = 0.0;
    REQUIRE(MatGetValue(K.get(), 0, 0, &diagonal) == PETSC_SUCCESS);
    REQUIRE(MatGetValue(K.get(), 0, 1, &off) == PETSC_SUCCESS);
    CHECK(diagonal == 8.0);
    CHECK(off == -8.0);
}

TEST_CASE("a copy of a term handle keeps a history of its own")
{
    elem::Term first{Spring{.k = 1.0}};
    const auto u = pair(0.0, 0.5);
    const auto v = pair(0.0, 2.0);
    first.commit(u);

    // The copy starts from the committed state of the original and then goes its own way.
    elem::Term second{first};
    second.commit(v);

    // The force at v is measured from the stretch that each handle committed itself.
    auto f_first = pair(0.0, 0.0);
    auto f_second = pair(0.0, 0.0);
    first.add_internal_force(v, f_first);
    second.add_internal_force(v, f_second);
    CHECK(entry(f_first.get(), 1) == 1.5);
    CHECK(entry(f_second.get(), 1) == 0.0);

    // Assigning a handle replaces its term with a copy of the other one, history included, and
    // a moved handle carries the term along.
    first = second;
    auto f_assigned = pair(0.0, 0.0);
    first.add_internal_force(v, f_assigned);
    CHECK(entry(f_assigned.get(), 1) == 0.0);

    elem::Term moved{std::move(second)};
    auto f_moved = pair(0.0, 0.0);
    moved.add_internal_force(u, f_moved);
    CHECK(entry(f_moved.get(), 1) == -1.5);
}
