// Tests for the K-NET and COSMOS V2 ground-motion parsers, trim() and format auto-detection.
//
// Recorded ground motions are not distributed with the repository. The K-NET and COSMOS V2
// cases read them from data/input/earthquakes/ when present and return without checks
// otherwise:
//   - Japan2011/Shiogama-MYG012/MYG0121103111446.EW   (K-NET)
//   - Chile2010/angol1002271.v2                        (COSMOS V2)
// The two-column cases write a synthetic pulse (tests/support/records.hh) in the build
// directory and always run.

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <string>
#include <vector>

#include "doctest.h"

#include "tests/support/library.hh"
#include "records.hh"

namespace {

std::filesystem::path base_path() {
#ifdef FALL_N_SOURCE_DIR
    return std::filesystem::path(FALL_N_SOURCE_DIR);
#else
    return std::filesystem::current_path();
#endif
}

std::filesystem::path eq_dir() {
    return base_path() / "data" / "input" / "earthquakes";
}

} // namespace


TEST_CASE("K-NET parse of the Shiogama MYG012 EW component") {
    auto path = eq_dir() / "Japan2011" / "Shiogama-MYG012" / "MYG0121103111446.EW";
    if (!std::filesystem::exists(path)) {
        MESSAGE("record not found, no checks run: " << path.string());
        return;
    }

    // scale = 0.01 → cm/s² (gal) → m/s²
    auto record = fall_n::bc::Accelerogram::from_knet(path, 0.01);

    // Header: sampling frequency 100 Hz → dt = 0.01 s
    CHECK(std::abs(record.dt() - 0.01) < 1e-6);
    // Duration 300 s → 30000 points at 100 Hz
    CHECK(record.num_samples() == 30000);
    CHECK(std::abs(record.duration() - 299.99) < 0.02);
    // Header: Max. Acc. = 1969.179 gal → 19.69 m/s²
    CHECK(std::abs(record.pga() - 19.69) < 1.0);
}


TEST_CASE("K-NET loads all three components") {
    auto dir = eq_dir() / "Japan2011" / "Shiogama-MYG012";
    if (!std::filesystem::exists(dir)) {
        MESSAGE("directory not found, no checks run: " << dir.string());
        return;
    }

    const char* suffixes[] = {"EW", "NS", "UD"};
    for (const auto* s : suffixes) {
        auto path = dir / ("MYG0121103111446." + std::string(s));
        auto record = fall_n::bc::Accelerogram::from_knet(path, 0.01);
        INFO("component " << s);
        CHECK(record.num_samples() > 1000);
    }
}


TEST_CASE("K-NET parse of the Tsukidate MYG004 EW component") {
    auto path = eq_dir() / "Japan2011" / "Tsukidate-MYG004" / "MYG0041103111446.EW";
    if (!std::filesystem::exists(path)) {
        MESSAGE("record not found, no checks run: " << path.string());
        return;
    }

    auto record = fall_n::bc::Accelerogram::from_knet(path, 0.01);

    CHECK(record.num_samples() > 1000);
    // Strong motion
    CHECK(record.pga() > 10.0);
}


// The "Max. Acc." value of a K-NET header, in gal.
double knet_header_max(const std::filesystem::path& path) {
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
    "Shiogama-MYG012/MYG0121103111446.EW", "Shiogama-MYG012/MYG0121103111446.UD"};

// NIED prints "Max. Acc." after subtracting the mean of the whole record; with that
// baseline the parsed peak reproduces the header to its printed precision (0.001 gal).
TEST_CASE("K-NET whole-record baseline reproduces the NIED header maximum") {
    for (const auto* rel : knet_records) {
        const auto path = eq_dir() / "Japan2011" / rel;
        if (!std::filesystem::exists(path)) {
            MESSAGE("record not found, no checks run: " << path.string());
            continue;
        }
        const auto record = fall_n::bc::Accelerogram::from_knet(
            path, {.scale = 1.0, .baseline = fall_n::bc::KnetBaseline::record});
        INFO(rel);
        CHECK(std::abs(record.pga() - knet_header_max(path)) <= 1.0e-3);
    }
}

// The pre-event baseline subtracts the mean of the first 5 s: that window then has zero mean,
// and the peak stays within a few gal of the header (the pre-event and whole-record means
// differ by up to 2 gal in these records).
TEST_CASE("K-NET pre-event baseline removes the mean of the first seconds") {
    for (const auto* rel : knet_records) {
        const auto path = eq_dir() / "Japan2011" / rel;
        if (!std::filesystem::exists(path)) {
            MESSAGE("record not found, no checks run: " << path.string());
            continue;
        }
        const auto record = fall_n::bc::Accelerogram::from_knet(
            path, {.scale = 1.0, .baseline = fall_n::bc::KnetBaseline::pre_event});
        const std::size_t n = 500;  // 5 s at 100 Hz
        REQUIRE(std::abs(record.dt() - 0.01) < 1.0e-12);
        double mean = 0.0;
        for (std::size_t i = 0; i < n; ++i) mean += record.values()[i];
        mean /= static_cast<double>(n);
        INFO(rel);
        CHECK(std::abs(mean) <= 1.0e-9);
        CHECK(std::abs(record.pga() - knet_header_max(path)) <= 3.0);
    }
}

// By default the counts keep their offset: the first 5 s of MYG012 EW average -21.823 gal,
// with the default options and with the scale-only overload.
TEST_CASE("K-NET keeps the offset of the counts by default") {
    const auto path = eq_dir() / "Japan2011" / "Shiogama-MYG012" / "MYG0121103111446.EW";
    if (!std::filesystem::exists(path)) {
        MESSAGE("record not found, no checks run: " << path.string());
        return;
    }
    const auto record = fall_n::bc::Accelerogram::from_knet(path, {.scale = 1.0});
    const auto scaled = fall_n::bc::Accelerogram::from_knet(path, 1.0);
    double mean = 0.0;
    for (std::size_t i = 0; i < 500; ++i) mean += record.values()[i];
    mean /= 500.0;
    CHECK(std::abs(mean - (-21.823)) <= 1.0e-3);
    CHECK(std::ranges::equal(scaled.values(), record.values()));
    CHECK_THROWS_AS(static_cast<void>(fall_n::bc::Accelerogram::from_knet(
                        path, {.baseline = fall_n::bc::KnetBaseline::pre_event,
                               .pre_event = 0.0})),
                    std::invalid_argument);
}


TEST_CASE("COSMOS V2 parse of the Chile 2010 Angol record") {
    auto path = eq_dir() / "Chile2010" / "angol1002271.v2";
    if (!std::filesystem::exists(path)) {
        MESSAGE("record not found, no checks run: " << path.string());
        return;
    }

    // scale = 0.01 → cm/s² → m/s²
    auto record = fall_n::bc::Accelerogram::from_cosmos_v2(path, 0.01);

    // Header: 18001 points, dt = 0.010 s, duration ≈ 180 s
    CHECK(std::abs(record.dt() - 0.01) < 1e-6);
    CHECK(record.num_samples() == 18001);
    CHECK(std::abs(record.duration() - 180.0) < 0.02);
    // Header: PEAK ACCELERATION = 683.735 cm/s² → 6.84 m/s²
    CHECK(std::abs(record.pga() - 6.84) < 0.5);
}


TEST_CASE("trim extracts a time window from a two-column record") {
    const auto synthetic = fall_n::test::two_column_record("parsers_two_column.dat");
    auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 1.0);

    auto trimmed = record.trim(2.0, 8.0);

    // Trimmed duration ≈ 6.0 s
    CHECK(std::abs(trimmed.duration() - 6.0) < 0.05);
    // The trimmed record starts at t = 0.
    CHECK(std::abs(trimmed.times().front()) < 1e-10);
    // dt is preserved.
    CHECK(std::abs(trimmed.dt() - record.dt()) < 1e-6);
    // Fewer points than the original
    CHECK(trimmed.num_samples() < record.num_samples());
    CHECK(trimmed.num_samples() > 100);
}


TEST_CASE("trim edge cases") {
    auto record = fall_n::bc::Accelerogram::from_vectors(
        {0.0, 1.0, 2.0, 3.0, 4.0},
        {1.0, 2.0, 3.0, 4.0, 5.0},
        "test");

    // The full range keeps all points.
    auto full = record.trim(0.0, 4.0);
    CHECK(full.num_samples() == 5);

    // Middle window
    auto mid = record.trim(1.0, 3.0);
    CHECK(mid.num_samples() == 3);
    CHECK(std::abs(mid.times().front()) < 1e-10);
    CHECK(std::abs(mid.duration() - 2.0) < 1e-10);
    CHECK(std::abs(mid.values().front() - 2.0) < 1e-10);

    // An inverted range throws.
    CHECK_THROWS_AS(static_cast<void>(record.trim(3.0, 1.0)), std::invalid_argument);
}


TEST_CASE("from_auto detects the record format") {
    // Two-column → from_file
    const auto synthetic = fall_n::test::two_column_record("parsers_two_column.dat");
    auto rec_tc = fall_n::bc::Accelerogram::from_auto(synthetic.path, 1.0);
    CHECK(rec_tc.num_samples() == synthetic.a.size());

    // K-NET → detected by "Origin Time"
    auto path_knet = eq_dir() / "Japan2011" / "Shiogama-MYG012" / "MYG0121103111446.EW";
    if (std::filesystem::exists(path_knet)) {
        auto rec_knet = fall_n::bc::Accelerogram::from_auto(path_knet, 0.01);
        CHECK(rec_knet.num_samples() > 1000);
        CHECK(std::abs(rec_knet.dt() - 0.01) < 1e-6);
    } else {
        MESSAGE("K-NET record not found, its checks not run");
    }

    // COSMOS V2 → detected by "CORRECTED ACCELEROGRAM"
    auto path_cos = eq_dir() / "Chile2010" / "angol1002271.v2";
    if (std::filesystem::exists(path_cos)) {
        auto rec_cos = fall_n::bc::Accelerogram::from_auto(path_cos, 0.01);
        CHECK(rec_cos.num_samples() > 1000);
        CHECK(std::abs(rec_cos.dt() - 0.01) < 1e-6);
    } else {
        MESSAGE("COSMOS V2 record not found, its checks not run");
    }
}


TEST_CASE("trimmed K-NET record as a time function") {
    auto path = eq_dir() / "Japan2011" / "Shiogama-MYG012" / "MYG0121103111446.EW";
    if (!std::filesystem::exists(path)) {
        MESSAGE("record not found, no checks run: " << path.string());
        return;
    }

    auto record = fall_n::bc::Accelerogram::from_knet(path, 0.01);

    // The most intense 30 s window
    auto trimmed = record.trim(50.0, 80.0);

    auto tf = trimmed.as_time_function();

    // Zero before and after the record
    CHECK(std::abs(tf(-1.0)) < 1e-10);
    CHECK(std::abs(tf(trimmed.duration() + 2.0)) < 1e-10);
    // Matches the record at a data point
    CHECK(std::abs(tf(0.0) - trimmed.values()[0]) < 1e-6);
    CHECK(std::abs(trimmed.duration() - 30.0) < 0.1);
}
