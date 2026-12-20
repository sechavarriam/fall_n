// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that an elem::PointRecord owns the plastic strain that its snapshot views, whatever way
// the record was copied or moved.

#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/elem/PointRecord.hh>

#include "doctest.h"

#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using fall_n::elem::PointRecord;

fall_n::elem::PointRecord make_record(double first)
{
    fall_n::elem::PointRecord record;
    record.stress = {1.0, 2.0};
    record.strain = {3.0, 4.0};
    record.plastic_strain = {first, 2.0, 3.0, 4.0, 5.0, 6.0};
    record.fields.plastic_strain = std::span<const double>{record.plastic_strain};
    record.fields.damage = 0.25;
    return record;
}

bool views_own_storage(const fall_n::elem::PointRecord& record)
{
    return record.fields.plastic_strain.has_value() &&
           record.fields.plastic_strain->data() == record.plastic_strain.data() &&
           record.fields.plastic_strain->size() == record.plastic_strain.size();
}

} // namespace

TEST_CASE("a copied record views its own plastic strain")
{
    auto source = std::make_unique<fall_n::elem::PointRecord>(make_record(1.0));
    const fall_n::elem::PointRecord copy{*source};
    fall_n::elem::PointRecord assigned = make_record(9.0);
    assigned = *source;

    REQUIRE(views_own_storage(copy));
    REQUIRE(views_own_storage(assigned));

    // The copies outlive the source.
    source.reset();
    CHECK((*copy.fields.plastic_strain)[0] == 1.0);
    CHECK((*assigned.fields.plastic_strain)[0] == 1.0);
    CHECK(copy.stress == std::vector{1.0, 2.0});
    CHECK(copy.strain == std::vector{3.0, 4.0});
    CHECK(copy.fields.damage == 0.25);
}

TEST_CASE("self-assignment and assignment between records keep the views")
{
    auto a = make_record(1.0);
    auto b = make_record(2.0);
    const auto& alias = a;
    a = alias;
    CHECK(views_own_storage(a));
    b = a;
    a.plastic_strain[0] = 7.0;
    REQUIRE(views_own_storage(b));
    CHECK((*b.fields.plastic_strain)[0] == 1.0);
}

TEST_CASE("a moved record keeps the view and a vector of records moves them")
{
    auto source = make_record(1.0);
    const fall_n::elem::PointRecord moved{std::move(source)};
    CHECK(views_own_storage(moved));
    // std::vector reallocates by move only when the move cannot throw.
    CHECK(std::is_nothrow_move_constructible_v<fall_n::elem::PointRecord>);

    std::vector<fall_n::elem::PointRecord> records;
    for (int i = 0; i < 20; ++i)
        records.push_back(make_record(i));
    const auto copies = records;
    for (int i = 0; i < 20; ++i) {
        CHECK(views_own_storage(records[i]));
        CHECK(views_own_storage(copies[i]));
        CHECK((*copies[i].fields.plastic_strain)[0] == i);
    }
}

TEST_CASE("a record without plastic strain, or with a view of other storage, copies it as it is")
{
    fall_n::elem::PointRecord elastic;
    elastic.stress = {1.0};
    const fall_n::elem::PointRecord elastic_copy{elastic};
    CHECK_FALSE(elastic_copy.fields.has_plastic_strain());

    const std::vector<double> state{0.1, 0.2};
    fall_n::elem::PointRecord external;
    external.fields.plastic_strain = std::span<const double>{state};
    const fall_n::elem::PointRecord external_copy{external};
    REQUIRE(external_copy.fields.has_plastic_strain());
    CHECK(external_copy.fields.plastic_strain->data() == state.data());
}
