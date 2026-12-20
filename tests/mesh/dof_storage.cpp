// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the DoF storage policies and Node<Dim, Storage>.

#include <cstddef>
#include <cstring>
#include <numeric>
#include <vector>

#include <petscsys.h>

#include "doctest.h"

#include <fall_n/mesh/DofStorage.hh>
#include <fall_n/Node.hh>

// ─── InlineDoFs ──────────────────────────────────────────────────────────────

TEST_CASE("inline storage starts empty with its fixed capacity")
{
    fall_n::mesh::InlineDofs<6> s;
    CHECK(s.size() == 0);
    CHECK(s.empty());
    CHECK(s.capacity() == 6);
}

TEST_CASE("inline storage resizes and gives element access")
{
    fall_n::mesh::InlineDofs<4> s;
    s.resize(3);
    REQUIRE(s.size() == 3);
    CHECK(!s.empty());

    // Initially zero
    for (std::size_t i = 0; i < 3; ++i)
        CHECK(s[i] == 0);

    s[0] = 10;
    s[1] = 20;
    s[2] = 30;
    CHECK(s.data()[0] == 10);
    CHECK(s.data()[1] == 20);
    CHECK(s.data()[2] == 30);
}

TEST_CASE("inline storage assigns from a range")
{
    fall_n::mesh::InlineDofs<6> s;
    PetscInt arr[] = {5, 6, 7};
    s.assign(arr, arr + 3);
    REQUIRE(s.size() == 3);
    CHECK((s[0] == 5 && s[1] == 6 && s[2] == 7));
}

TEST_CASE("inline storage iterates its elements")
{
    fall_n::mesh::InlineDofs<4> s;
    s.resize(3);
    s[0] = 1;
    s[1] = 2;
    s[2] = 3;

    PetscInt sum = 0;
    for (auto v : s)
        sum += v;
    CHECK(sum == 6);
}

// ─── DynamicDoFStorage ───────────────────────────────────────────────────────

TEST_CASE("dynamic storage starts empty")
{
    fall_n::mesh::DynamicDofs s;
    CHECK(s.size() == 0);
    CHECK(s.empty());
}

TEST_CASE("dynamic storage resizes and gives element access")
{
    fall_n::mesh::DynamicDofs s;
    s.resize(5);
    REQUIRE(s.size() == 5);
    for (std::size_t i = 0; i < 5; ++i)
        s[i] = static_cast<PetscInt>(i * 10);
    CHECK(s[3] == 30);
}

TEST_CASE("dynamic storage assigns from a range")
{
    fall_n::mesh::DynamicDofs s;
    PetscInt arr[] = {100, 200, 300, 400};
    s.assign(arr, arr + 4);
    REQUIRE(s.size() == 4);
    CHECK(s[2] == 300);
}

TEST_CASE("dynamic storage has no capacity limit")
{
    fall_n::mesh::DynamicDofs s;
    s.resize(1000);
    REQUIRE(s.size() == 1000);
    s[999] = 42;
    CHECK(s[999] == 42);
}

// ─── SmallDoFs (small buffer optimization) ──────────────────────────────────

TEST_CASE("small buffer storage starts empty with its inline capacity")
{
    fall_n::mesh::SmallDofs<4> s;
    CHECK(s.size() == 0);
    CHECK(s.empty());
    CHECK(s.capacity() == 4);
}

TEST_CASE("small buffer storage within the inline capacity")
{
    fall_n::mesh::SmallDofs<4> s;
    s.resize(3); // within inline capacity
    REQUIRE(s.size() == 3);
    s[0] = 10;
    s[1] = 20;
    s[2] = 30;
    CHECK(s.data()[1] == 20);
}

TEST_CASE("small buffer storage falls back to the heap")
{
    fall_n::mesh::SmallDofs<2> s;
    s.resize(10); // exceeds inline capacity → heap
    REQUIRE(s.size() == 10);
    CHECK(s.capacity() >= 10);
    for (std::size_t i = 0; i < 10; ++i)
        s[i] = static_cast<PetscInt>(i);
    CHECK(s[9] == 9);
}

TEST_CASE("small buffer storage copies inline data")
{
    fall_n::mesh::SmallDofs<4> a;
    a.resize(3);
    a[0] = 1;
    a[1] = 2;
    a[2] = 3;

    fall_n::mesh::SmallDofs<4> b = a; // copy ctor
    REQUIRE(b.size() == 3);
    CHECK((b[0] == 1 && b[1] == 2 && b[2] == 3));

    // Mutating the copy does not affect the source
    b[0] = 99;
    CHECK(a[0] == 1);
}

TEST_CASE("small buffer storage deep-copies heap data")
{
    fall_n::mesh::SmallDofs<2> a;
    a.resize(5); // heap path
    for (std::size_t i = 0; i < 5; ++i)
        a[i] = static_cast<PetscInt>(i * 10);

    fall_n::mesh::SmallDofs<2> b = a;
    REQUIRE(b.size() == 5);
    CHECK(b[3] == 30);

    b[3] = 999;
    CHECK(a[3] == 30); // deep copy: source unchanged
}

TEST_CASE("small buffer storage moves inline data")
{
    fall_n::mesh::SmallDofs<4> a;
    a.resize(3);
    a[0] = 7;
    a[1] = 8;
    a[2] = 9;

    fall_n::mesh::SmallDofs<4> b = std::move(a);
    REQUIRE(b.size() == 3);
    CHECK((b[0] == 7 && b[2] == 9));
    CHECK(a.size() == 0); // moved-from is empty // NOLINT
}

TEST_CASE("small buffer storage moves heap data")
{
    fall_n::mesh::SmallDofs<2> a;
    a.resize(8);
    for (std::size_t i = 0; i < 8; ++i)
        a[i] = static_cast<PetscInt>(i);

    fall_n::mesh::SmallDofs<2> b = std::move(a);
    REQUIRE(b.size() == 8);
    CHECK(b[7] == 7);
    CHECK(a.size() == 0); // NOLINT
}

TEST_CASE("small buffer storage copy assignment")
{
    fall_n::mesh::SmallDofs<4> a, b;
    a.resize(2);
    a[0] = 5;
    a[1] = 6;
    b.resize(3);
    b[0] = 10;
    b[1] = 20;
    b[2] = 30;

    b = a;
    REQUIRE(b.size() == 2);
    CHECK((b[0] == 5 && b[1] == 6));
}

TEST_CASE("small buffer storage iterates its elements")
{
    fall_n::mesh::SmallDofs<6> s;
    s.resize(4);
    for (std::size_t i = 0; i < 4; ++i)
        s[i] = static_cast<PetscInt>(i + 1);

    PetscInt sum = 0;
    for (auto v : s)
        sum += v;
    CHECK(sum == 10); // 1+2+3+4
}

// ─── Concepts ────────────────────────────────────────────────────────────────

TEST_CASE("storage policies satisfy the DoF storage concept")
{
    static_assert(fall_n::mesh::DofStorage<fall_n::mesh::InlineDofs<3>>);
    static_assert(fall_n::mesh::DofStorage<fall_n::mesh::InlineDofs<6>>);
    static_assert(fall_n::mesh::DofStorage<fall_n::mesh::DynamicDofs>);
    static_assert(fall_n::mesh::DofStorage<fall_n::mesh::SmallDofs<2>>);
    static_assert(fall_n::mesh::DofStorage<fall_n::mesh::SmallDofs<6>>);
}

// ─── Node<Dim, Storage> ──────────────────────────────────────────────────────

TEST_CASE("node construction")
{
    fall_n::Node<3> n{0, 1.0, 2.0, 3.0};
    CHECK(n.id() == 0);
    CHECK(n.coord(0) == 1.0);
    CHECK(n.coord(1) == 2.0);
    CHECK(n.coord(2) == 3.0);
    CHECK(n.num_dofs() == 0);
    CHECK(n.dim == 3);
}

TEST_CASE("node set_num_dof zero-initializes the indices")
{
    fall_n::Node<3> n{5, 0.0, 0.0, 0.0};
    n.set_num_dof(3);
    REQUIRE(n.num_dofs() == 3);
    for (std::size_t i = 0; i < 3; ++i)
        CHECK(n.dofs()[i] == 0);
}

TEST_CASE("node sets single dof indices")
{
    fall_n::Node<2> n{0, 0.0, 0.0};
    n.set_num_dof(2);
    n.set_dof_index(0, 42);
    n.set_dof_index(1, 43);
    CHECK(n.dofs()[0] == 42);
    CHECK(n.dofs()[1] == 43);
}

TEST_CASE("node sets dof indices from a range")
{
    fall_n::Node<3> n{0, 0.0, 0.0, 0.0};
    // Same flow as Model::set_dof_index:
    //   1. set_num_dof from element setup
    //   2. set_dof_index from PetscSection
    n.set_num_dof(3);
    auto idxs = std::ranges::iota_view{PetscInt(10), PetscInt(13)};
    n.set_dof_index(idxs);
    REQUIRE(n.num_dofs() == 3);
    CHECK(n.dofs()[0] == 10);
    CHECK(n.dofs()[1] == 11);
    CHECK(n.dofs()[2] == 12);
}

TEST_CASE("node sieve id")
{
    fall_n::Node<3> n{0, 0.0, 0.0, 0.0};
    CHECK(!n.plex_id.has_value());

    n.set_plex_id(42);
    REQUIRE(n.plex_id.has_value());
    CHECK(n.plex_id.value() == 42);
}

TEST_CASE("node with inline storage")
{
    fall_n::Node<3, fall_n::mesh::InlineDofs<3>> n{0, 1.0, 2.0, 3.0};
    n.set_num_dof(3);
    n.set_dof_index(0, 100);
    n.set_dof_index(1, 101);
    n.set_dof_index(2, 102);
    CHECK(n.dofs()[2] == 102);
}

TEST_CASE("node with dynamic storage")
{
    fall_n::Node<3, fall_n::mesh::DynamicDofs> n{0, 0.0, 0.0, 0.0};
    n.set_num_dof(100); // unusual but valid
    REQUIRE(n.num_dofs() == 100);
    n.set_dof_index(99, 999);
    CHECK(n.dofs()[99] == 999);
}

TEST_CASE("node types satisfy the point concept")
{
    static_assert(fall_n::geom::MutablePoint<fall_n::Node<3>>);
}

TEST_CASE("node dof span is contiguous")
{
    fall_n::Node<3> n{0, 0.0, 0.0, 0.0};
    n.set_num_dof(3);
    auto idxs = std::ranges::iota_view{PetscInt(0), PetscInt(3)};
    n.set_dof_index(idxs);

    auto sp = n.dofs();
    // PETSc requires a contiguous pointer.
    CHECK(sp.data() != nullptr);
    REQUIRE(sp.size() == 3);
    CHECK((sp[0] == 0 && sp[1] == 1 && sp[2] == 2));
}

TEST_CASE("node array constructor")
{
    const std::array<double, 3> coords{1.5, -2.0, 4.25};
    fall_n::Node<3> n{7, coords};
    CHECK(n.id() == 7);
    CHECK(n.coord() == coords);
}

TEST_CASE("node copies have value semantics")
{
    fall_n::Node<3> a{0, 1.0, 2.0, 3.0};
    a.set_num_dof(3);
    a.set_dof_index(0, 10);
    a.set_dof_index(1, 11);
    a.set_dof_index(2, 12);

    fall_n::Node<3> b = a; // copy
    CHECK(b.dofs()[0] == 10);

    // Mutating the copy does not affect the source: no shared storage.
    b.set_dof_index(0, 999);
    CHECK(a.dofs()[0] == 10);
    CHECK(b.dofs()[0] == 999);
}
