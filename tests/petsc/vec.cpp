// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the two vector spaces of a model as two types, petsc::Unknowns and petsc::DofField:
// the conversion rules (explicit from a raw Vec, implicit to it, no crossing), the owners, the
// factories and the passages between the spaces on a cube with one clamped face.

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace petsc = fall_n::petsc;
using petsc::DMLocalVector;
using petsc::DofField;
using petsc::OwnedDofField;
using petsc::OwnedUnknowns;
using petsc::OwnedVec;
using petsc::Unknowns;

// Explicit from a raw Vec, implicit to it.
static_assert(std::constructible_from<Unknowns, Vec>);
static_assert(std::constructible_from<DofField, Vec>);
static_assert(!std::convertible_to<Vec, Unknowns>);
static_assert(!std::convertible_to<Vec, DofField>);
static_assert(std::convertible_to<Unknowns, Vec>);
static_assert(std::convertible_to<DofField, Vec>);

// No vector of one space is built from a vector of the other, from its owner or from a lease.
static_assert(!std::constructible_from<Unknowns, DofField>);
static_assert(!std::constructible_from<DofField, Unknowns>);
static_assert(!std::constructible_from<Unknowns, const OwnedDofField&>);
static_assert(!std::constructible_from<DofField, const OwnedUnknowns&>);
static_assert(!std::constructible_from<Unknowns, const DMLocalVector&>);

// An owner and a lease give the handle of their space, and only that one.
static_assert(std::convertible_to<const OwnedUnknowns&, Unknowns>);
static_assert(std::convertible_to<const OwnedDofField&, DofField>);
static_assert(std::convertible_to<const DMLocalVector&, DofField>);
static_assert(!std::convertible_to<const OwnedUnknowns&, DofField>);
static_assert(!std::convertible_to<const OwnedDofField&, Unknowns>);
static_assert(!std::convertible_to<const DMLocalVector&, Unknowns>);
static_assert(!std::convertible_to<const OwnedVec&, Unknowns>);
static_assert(!std::convertible_to<const OwnedVec&, DofField>);

// A handle is a pointer; an owner moves and does not copy.
static_assert(std::is_trivially_copyable_v<Unknowns> && sizeof(Unknowns) == sizeof(Vec));
static_assert(std::is_trivially_copyable_v<DofField> && sizeof(DofField) == sizeof(Vec));
static_assert(std::movable<OwnedUnknowns> && !std::copyable<OwnedUnknowns>);
static_assert(std::movable<OwnedDofField> && !std::copyable<OwnedDofField>);

// An operation overloaded by space takes each argument in its own form, and a raw Vec or an
// untyped owner in none.
struct Problem {
    int commit(Unknowns);
    char commit(DofField);
};
template <typename A>
using Chosen = decltype(std::declval<Problem&>().commit(std::declval<A>()));
static_assert(std::same_as<Chosen<Unknowns>, int>);
static_assert(std::same_as<Chosen<DofField>, char>);
static_assert(std::same_as<Chosen<const OwnedUnknowns&>, int>);
static_assert(std::same_as<Chosen<const OwnedDofField&>, char>);
static_assert(std::same_as<Chosen<const DMLocalVector&>, char>);
template <typename P, typename A>
concept CommittingWith = requires(P& p, A a) { p.commit(a); };
static_assert(!CommittingWith<Problem, Vec>);
static_assert(!CommittingWith<Problem, const OwnedVec&>);

// The probes of the concepts: a member with the handle type holds, and one with a raw Vec or
// with the other space does not.
template <typename T>
concept ForceAdding = requires(T t, petsc::detail::AsDofField u) { t.add_internal_force(u, u); };
template <typename T>
concept RawForceAdding = requires(T t, petsc::detail::AsRawVec u) { t.add_internal_force(u, u); };
struct TypedTerm {
    void add_internal_force(DofField, DofField);
};
struct RefTerm {
    void add_internal_force(const DofField&, const DofField&);
};
struct RawTerm {
    void add_internal_force(Vec, Vec);
};
struct WrongTerm {
    void add_internal_force(Unknowns, Unknowns);
};
static_assert(ForceAdding<TypedTerm> && !RawForceAdding<TypedTerm>);
static_assert(ForceAdding<RefTerm>);
static_assert(!ForceAdding<RawTerm> && RawForceAdding<RawTerm>);
static_assert(!ForceAdding<WrongTerm>);

// The passages take one direction each, and duplicate keeps the space.
template <typename A, typename B>
concept ToDofField = requires(DM dm, A a, B b) { petsc::to_dof_field(dm, a, INSERT_VALUES, b); };
template <typename A, typename B>
concept ToUnknowns = requires(DM dm, A a, B b) { petsc::to_unknowns(dm, a, ADD_VALUES, b); };
static_assert(ToDofField<Unknowns, DofField>);
static_assert(ToDofField<const OwnedUnknowns&, const DMLocalVector&>);
static_assert(!ToDofField<DofField, Unknowns>);
static_assert(!ToDofField<Unknowns, Unknowns>);
static_assert(!ToDofField<Vec, Vec>);
static_assert(ToUnknowns<DofField, Unknowns>);
static_assert(!ToUnknowns<Unknowns, DofField>);
static_assert(std::same_as<decltype(petsc::duplicate(std::declval<Unknowns>())), OwnedUnknowns>);
static_assert(std::same_as<decltype(petsc::duplicate(std::declval<DofField>())), OwnedDofField>);
static_assert(
    std::same_as<decltype(petsc::duplicate(std::declval<const DMLocalVector&>())), OwnedDofField>);

using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<SolidElement>;

PetscInt size_of(Vec v)
{
    PetscInt n = 0;
    REQUIRE(VecGetSize(v, &n) == 0);
    return n;
}

double sum_of(Vec v)
{
    PetscScalar total = 0.0;
    REQUIRE(VecSum(v, &total) == 0);
    return static_cast<double>(total);
}

} // namespace

TEST_CASE("the factories give zero vectors of the two layouts of a model")
{
    // One Hex8 cell clamped at z = 0: four free nodes and four constrained ones.
    auto [domain, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                       .height = 1.0,
                                                                       .length = 1.0,
                                                                       .num_cells_x = 1,
                                                                       .num_cells_y = 1,
                                                                       .num_cells_z = 1});
    SolidModel model{domain, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    DM dm = model.dm();

    const OwnedUnknowns u = petsc::make_unknowns(dm);
    const OwnedDofField field = petsc::make_dof_field(dm);
    REQUIRE(static_cast<bool>(u));
    REQUIRE(static_cast<bool>(field));
    CHECK(size_of(u) == 12);
    CHECK(size_of(field) == 24);
    CHECK(sum_of(u) == 0.0);
    CHECK(sum_of(field) == 0.0);

    // The vectors of the model are DOF fields, and a duplicate keeps the layout.
    const DofField accepted = model.displacement();
    CHECK(size_of(accepted) == 24);
    const OwnedDofField copy = petsc::duplicate(accepted);
    CHECK(size_of(copy) == 24);
    const OwnedUnknowns twin = petsc::duplicate(u);
    CHECK(size_of(twin) == 12);

    // A lease of the DM is a DOF field too.
    const DMLocalVector lease{dm};
    const DofField borrowed = lease;
    CHECK(size_of(borrowed) == 24);
}

TEST_CASE("the passages between the spaces leave the constrained entries out")
{
    auto [domain, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                       .height = 1.0,
                                                                       .length = 1.0,
                                                                       .num_cells_x = 1,
                                                                       .num_cells_y = 1,
                                                                       .num_cells_z = 1});
    SolidModel model{domain, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    DM dm = model.dm();

    // Unknowns 1, 2, ..., 12 into a DOF field that holds 7 everywhere: the free entries take
    // their unknown and the constrained ones keep the 7.
    const OwnedUnknowns u = petsc::make_unknowns(dm);
    PetscScalar* values = nullptr;
    REQUIRE(VecGetArray(u, &values) == 0);
    for (PetscInt i = 0; i < 12; ++i) {
        values[i] = static_cast<PetscScalar>(i + 1);
    }
    REQUIRE(VecRestoreArray(u, &values) == 0);
    const OwnedDofField field = petsc::make_dof_field(dm);
    REQUIRE(VecSet(field, 7.0) == 0);
    petsc::to_dof_field(dm, u, INSERT_VALUES, field);
    CHECK(sum_of(field) == doctest::Approx(78.0 + 12.0 * 7.0));

    // A DOF field of ones, added into the unknowns: each unknown receives its own entry, on
    // one rank, and the twelve constrained entries drop out.
    const OwnedDofField ones = petsc::make_dof_field(dm);
    REQUIRE(VecSet(ones, 1.0) == 0);
    const OwnedUnknowns gathered = petsc::make_unknowns(dm);
    petsc::to_unknowns(dm, ones, ADD_VALUES, gathered);
    CHECK(sum_of(gathered) == doctest::Approx(12.0));

    // The two passages are transposes of each other on the free entries: f · lift(u) equals
    // gather(f) · u when the constrained entries of the lifted field are zero.
    const OwnedDofField lifted = petsc::make_dof_field(dm);
    petsc::to_dof_field(dm, u, INSERT_VALUES, lifted);
    PetscScalar on_field = 0.0;
    PetscScalar on_unknowns = 0.0;
    REQUIRE(VecDot(ones, lifted, &on_field) == 0);
    REQUIRE(VecDot(gathered, u, &on_unknowns) == 0);
    CHECK(static_cast<double>(on_field) == doctest::Approx(static_cast<double>(on_unknowns)));
    CHECK(static_cast<double>(on_field) == doctest::Approx(78.0));
}

TEST_CASE("an owner of a typed vector moves, and an empty one names no vector")
{
    Vec raw = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, 3, &raw) == 0);
    OwnedUnknowns first{raw};
    REQUIRE(static_cast<bool>(first));
    CHECK(first.get() == raw);
    const Unknowns view = first;
    CHECK(view.get() == raw);

    OwnedUnknowns second = std::move(first);
    CHECK(!first); // NOLINT(bugprone-use-after-move): the test reads the moved-from owner
    CHECK(second.get() == raw);

    second.reset();
    CHECK(!second);
    const Unknowns none = second;
    CHECK(!none);
    CHECK(Unknowns{}.get() == nullptr);
    CHECK(DofField{}.get() == nullptr);
}
