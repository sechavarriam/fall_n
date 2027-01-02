// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that an elem::PointRecord holds its data by value: a copy does not depend on its source
// nor on the state that filled it, whatever way the record was copied or moved.

#include <fall_n/elem/PointRecord.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/FieldSnapshot.hh>

#include "doctest.h"

#include <array>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using fall_n::elem::PointRecord;

PointRecord make_record(double first)
{
    PointRecord record;
    record.stress = {1.0, 2.0};
    record.strain = {3.0, 4.0};
    {
        // The source of the plastic strain does not outlive the record.
        const std::array plastic{first, 2.0, 3.0, 4.0, 5.0, 6.0};
        fall_n::mat::set_plastic_strain(record.fields, plastic);
    }
    record.fields.damage = 0.25;
    record.extra.scalar("moisture", first);
    record.extra.vector("fiber_axis", std::array{0.0, 1.0, 0.0});
    return record;
}

} // namespace

TEST_CASE("a copied record does not depend on its source")
{
    auto source = std::make_unique<PointRecord>(make_record(1.0));
    const PointRecord copy{*source};
    PointRecord assigned = make_record(9.0);
    assigned = *source;

    // The copies outlive the source.
    source.reset();
    for (const PointRecord* record : std::array<const PointRecord*, 2>{&copy, &assigned}) {
        REQUIRE(record->fields.has_plastic_strain());
        CHECK(record->fields.plastic_strain->size() == 6);
        CHECK((*record->fields.plastic_strain)[0] == 1.0);
        CHECK((*record->fields.plastic_strain)[5] == 6.0);
        CHECK(record->stress == std::vector{1.0, 2.0});
        CHECK(record->strain == std::vector{3.0, 4.0});
        CHECK(record->fields.damage == 0.25);
        REQUIRE(record->extra.num_fields() == 2);
        CHECK((*record->extra.find("moisture"))[0] == 1.0);
        CHECK(record->extra.find("fiber_axis")->size() == 3);
    }
}

TEST_CASE("a copy and its source change apart")
{
    auto a = make_record(1.0);
    auto b = a;
    a.fields.damage = 0.75;
    a.extra.clear();
    a.extra.scalar("moisture", 7.0);
    CHECK(b.fields.damage == 0.25);
    CHECK((*b.extra.find("moisture"))[0] == 1.0);
    CHECK(b.extra.find("fiber_axis"));
    CHECK(!a.extra.find("fiber_axis"));
}

TEST_CASE("a vector of records moves them")
{
    // std::vector reallocates by move only when the move cannot throw.
    CHECK(std::is_nothrow_move_constructible_v<PointRecord>);

    std::vector<PointRecord> records;
    for (int i = 0; i < 20; ++i) {
        records.push_back(make_record(i));
    }
    const auto copies = records;
    for (int i = 0; i < 20; ++i) {
        CHECK((*records[i].fields.plastic_strain)[0] == i);
        CHECK((*copies[i].fields.plastic_strain)[0] == i);
        CHECK((*copies[i].extra.find("moisture"))[0] == i);
    }
}

TEST_CASE("a record of an elastic point has no fields")
{
    PointRecord elastic;
    elastic.stress = {1.0};
    const PointRecord copy{elastic};
    CHECK_FALSE(copy.fields.has_plastic_strain());
    CHECK(copy.extra.num_fields() == 0);
}
