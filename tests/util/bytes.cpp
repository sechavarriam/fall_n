// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests util::ByteWriter and util::ByteReader, which give values back with their bits and in their
// order and refuse to read past the end, and the names that util::type_name gives.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

/// A struct with bytes that belong to no member, after the flag and after the letter.
struct Padded {
    bool flag;
    double value;
    char letter;
};
static_assert(sizeof(Padded) > sizeof(bool) + sizeof(double) + sizeof(char));

/// The bytes that a writer gives for a Padded whose memory held a pattern before its members.
std::vector<std::byte> bytes_over(int pattern)
{
    std::array<Padded, 2> values;
    std::memset(values.data(), pattern, sizeof(values));
    for (Padded& entry : values) {
        entry.flag = true;
        entry.value = 2.5;
        entry.letter = 'x';
    }
    util::ByteWriter out;
    out.write(values[0]);
    out.write_all(std::span<const Padded>{values});
    return {out.bytes().begin(), out.bytes().end()};
}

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

TEST_CASE("the padding of a struct does not change what is read")
{
    const std::vector<std::byte> clean = bytes_over(0x00);
    const std::vector<std::byte> dirty = bytes_over(0xFF);
    CHECK(clean.size() == 3 * sizeof(Padded));
#if __has_builtin(__builtin_clear_padding)
    CHECK(std::ranges::equal(clean, dirty));
#endif
    util::ByteReader in{dirty};
    for (int i = 0; i < 3; ++i) {
        Padded value{};
        in.read(value);
        CHECK(value.flag);
        CHECK(value.value == 2.5);
        CHECK(value.letter == 'x');
    }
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
