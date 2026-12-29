// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests util::ByteWriter and util::ByteReader, which give values back with their bits and in their
// order and refuse to read past the end, and the names that util::type_name gives.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/type_name.hh>

namespace {

namespace util = fall_n::util;

struct Pair {
    double value{0.0};
    int count{0};
    bool operator==(const Pair&) const = default;
};

static_assert(util::ByteCopyable<Pair> && util::ByteCopyable<double>);
static_assert(!util::ByteCopyable<double*> && !util::ByteCopyable<std::vector<int>>);

static_assert(util::type_name<int>() == "int");
static_assert(util::type_name<util::ByteWriter>() == "fall_n::util::ByteWriter");

} // namespace

TEST_CASE("values come back in the order in which they were written")
{
    util::ByteWriter out;
    const std::array<double, 3> values{0.1, -0.0, 1.0e-300};
    out.write(std::uint64_t{7});
    out.write(Pair{.value = 2.5, .count = -3});
    out.write_all(std::span<const double>{values});
    CHECK(out.bytes().size() == sizeof(std::uint64_t) + sizeof(Pair) + sizeof(values));

    util::ByteReader in{out.bytes()};
    std::uint64_t number = 0;
    Pair pair;
    std::array<double, 3> read{};
    in.read(number);
    in.read(pair);
    in.read_all(std::span<double>{read});
    CHECK(number == 7);
    CHECK(pair == Pair{.value = 2.5, .count = -3});
    CHECK(read == values);
    CHECK(in.remaining() == 0);
}

TEST_CASE("a reader does not go past the last byte")
{
    util::ByteWriter out;
    out.write(1.5F);
    util::ByteReader in{out.bytes()};
    double value = 4.0;
    CHECK_THROWS_AS(in.read(value), fall_n::Error);
    CHECK(value == 4.0);
    CHECK(in.remaining() == sizeof(float));

    out.clear();
    CHECK(out.bytes().empty());
}
