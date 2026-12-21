// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The K-NET and COSMOS V2 readers of bc::Accelerogram on recorded ground motions.
//
// Recorded ground motions are not distributed with the repository, because their licences
// do not allow it. This test carries the CTest label `data` and reads the records under the
// directory named by FALL_N_DATA_DIR:
//   earthquakes/Japan2011/Shiogama-MYG012/MYG0121103111446.{EW,NS,UD}   (K-NET, NIED)
//   earthquakes/Japan2011/Tsukidate-MYG004/MYG0041103111446.{EW,NS,UD}  (K-NET, NIED)
//   earthquakes/Chile2010/angol1002271.v2                              (COSMOS V2, RENADIC)
// A case whose record is missing skips, and the test exits with 77, which CTest reports as
// skipped. bc.accelerogram_parsers checks the same readers on synthetic files.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>

#include "doctest.h"

#include <fall_n/bc/Accelerogram.hh>
#include "paths.hh"
#include "skip.hh"

namespace {

std::optional<std::filesystem::path> record_file(const std::string& rel)
{
    auto path = fall_n::test::external_data("earthquakes/" + rel);
    if (!path)
        fall_n::test::skip("FALL_N_DATA_DIR does not hold earthquakes/" + rel);
    return path;
}

// The "Max. Acc." value of a K-NET header, in gal.
double knet_header_max(const std::filesystem::path& path)
{
    std::ifstream in(path);
    std::string line;
    for (int h = 0; h < 17 && std::getline(in, line); ++h) {
        if (line.find("Max. Acc.") != std::string::npos)
            return std::stod(line.substr(line.find_last_of(' ') + 1));
    }
    return -1.0;
}

const char* const knet_records[] = {
    "Tsukidate-MYG004/MYG0041103111446.NS", "Tsukidate-MYG004/MYG0041103111446.EW",
    "Tsukidate-MYG004/MYG0041103111446.UD", "Shiogama-MYG012/MYG0121103111446.NS",
    "Shiogama-MYG012/MYG0121103111446.EW",  "Shiogama-MYG012/MYG0121103111446.UD"};

} // namespace

TEST_CASE("K-NET parse of the Shiogama MYG012 EW component")
{
    const auto path = record_file("Japan2011/Shiogama-MYG012/MYG0121103111446.EW");
    if (!path)
        return;

    // scale = 0.01 turns gal into m/s^2
    const auto record = fall_n::bc::Accelerogram::from_knet(*path, 0.01);

    // Header: sampling frequency 100 Hz, duration 300 s
    CHECK(record.dt() == 0.01);
    CHECK(record.num_samples() == 30000);
    CHECK(std::abs(record.duration() - 299.99) < 1e-9);
    // Header: Max. Acc. = 1969.179 gal after removing the mean; the counts keep an offset of
    // about 22 gal here, so the raw peak is within 0.3 m/s^2 of it.
    CHECK(std::abs(record.pga() - 19.69179) < 0.3);
}

TEST_CASE("K-NET whole-record baseline reproduces the NIED header maximum")
{
    // NIED prints "Max. Acc." after subtracting the mean of the whole record; with that
    // baseline the parsed peak reproduces the header to its printed precision (0.001 gal).
    for (const auto* rel : knet_records) {
        const auto path = record_file(std::string{"Japan2011/"} + rel);
        if (!path)
            continue;
        const auto record = fall_n::bc::Accelerogram::from_knet(
            *path, {.scale = 1.0, .baseline = fall_n::bc::KnetBaseline::record});
        INFO(rel);
        CHECK(record.num_samples() > 1000);
        CHECK(std::abs(record.pga() - knet_header_max(*path)) <= 1.0e-3);
    }
}

TEST_CASE("K-NET pre-event baseline removes the mean of the first seconds")
{
    // That window then has zero mean, and the peak stays within a few gal of the header (the
    // pre-event and whole-record means differ by up to 2 gal in these records).
    for (const auto* rel : knet_records) {
        const auto path = record_file(std::string{"Japan2011/"} + rel);
        if (!path)
            continue;
        const auto record = fall_n::bc::Accelerogram::from_knet(
            *path, {.scale = 1.0, .baseline = fall_n::bc::KnetBaseline::pre_event});
        const std::size_t n = 500; // 5 s at 100 Hz
        REQUIRE(std::abs(record.dt() - 0.01) < 1.0e-12);
        double mean = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            mean += record.values()[i];
        mean /= static_cast<double>(n);
        INFO(rel);
        CHECK(std::abs(mean) <= 1.0e-9);
        CHECK(std::abs(record.pga() - knet_header_max(*path)) <= 3.0);
    }
}

TEST_CASE("K-NET keeps the offset of the counts by default")
{
    // The first 5 s of MYG012 EW average -21.823 gal, with the default options and with the
    // scale-only overload.
    const auto path = record_file("Japan2011/Shiogama-MYG012/MYG0121103111446.EW");
    if (!path)
        return;
    const auto record = fall_n::bc::Accelerogram::from_knet(*path, {.scale = 1.0});
    const auto scaled = fall_n::bc::Accelerogram::from_knet(*path, 1.0);
    double mean = 0.0;
    for (std::size_t i = 0; i < 500; ++i)
        mean += record.values()[i];
    mean /= 500.0;
    CHECK(std::abs(mean - (-21.823)) <= 1.0e-3);
    CHECK(std::ranges::equal(scaled.values(), record.values()));
}

TEST_CASE("COSMOS V2 parse of the Chile 2010 Angol record")
{
    const auto path = record_file("Chile2010/angol1002271.v2");
    if (!path)
        return;

    // scale = 0.01 turns cm/s^2 into m/s^2
    const auto record = fall_n::bc::Accelerogram::from_cosmos(*path, 0.01);

    // Header: 18001 points at 0.010 s, PEAK ACCELERATION = 683.735 cm/s^2 at 50.150 s
    CHECK(record.dt() == 0.01);
    CHECK(record.num_samples() == 18001);
    CHECK(std::abs(record.duration() - 180.0) < 1e-9);
    CHECK(std::abs(record.pga() - 6.83735) <= 5.0e-6);
    CHECK(std::abs(record.pga_time() - 50.15) < 1e-9);
}

TEST_CASE("from_auto detects the recorded formats")
{
    const auto knet = record_file("Japan2011/Shiogama-MYG012/MYG0121103111446.EW");
    const auto cosmos = record_file("Chile2010/angol1002271.v2");
    if (!knet || !cosmos)
        return;
    CHECK(std::ranges::equal(fall_n::bc::Accelerogram::from_auto(*knet, 0.01).values(),
                             fall_n::bc::Accelerogram::from_knet(*knet, 0.01).values()));
    CHECK(std::ranges::equal(fall_n::bc::Accelerogram::from_auto(*cosmos, 0.01).values(),
                             fall_n::bc::Accelerogram::from_cosmos(*cosmos, 0.01).values()));
}

TEST_CASE("a trimmed K-NET record as a time function")
{
    const auto path = record_file("Japan2011/Shiogama-MYG012/MYG0121103111446.EW");
    if (!path)
        return;
    const auto record = fall_n::bc::Accelerogram::from_knet(*path, 0.01);

    // The most intense 30 s window
    const auto trimmed = record.trim(50.0, 80.0);
    const auto tf = trimmed.as_time_function();

    CHECK(trimmed.num_samples() == 3001);
    CHECK(std::abs(trimmed.duration() - 30.0) < 1e-9);
    CHECK(tf(-1.0) == 0.0);
    CHECK(tf(trimmed.duration() + 2.0) == 0.0);
    CHECK(tf(0.0) == doctest::Approx(trimmed.values()[0]).epsilon(1e-12));
    CHECK(trimmed.values()[0] == record.values()[5000]);
}
