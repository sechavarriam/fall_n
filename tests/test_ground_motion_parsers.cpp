// Tests for the K-NET and COSMOS V2 ground-motion parsers, trim() and format auto-detection.
//
// Earthquake records under data/input/earthquakes/:
//   - Japan2011/Shiogama-MYG012/MYG0121103111446.EW   (K-NET)
//   - Chile2010/angol1002271.v2                        (COSMOS V2)
//   - el_centro_1940_ns.dat                            (two-column)
// A test case whose K-NET or COSMOS record is absent returns without checks;
// the El Centro record is required.

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "doctest.h"

#include "header_files.hh"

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
    auto record = fall_n::bc::GroundMotionRecord::from_knet(path, 0.01);

    // Header: sampling frequency 100 Hz → dt = 0.01 s
    CHECK(std::abs(record.dt() - 0.01) < 1e-6);
    // Duration 300 s → 30000 points at 100 Hz
    CHECK(record.num_points() == 30000);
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
        auto record = fall_n::bc::GroundMotionRecord::from_knet(path, 0.01);
        INFO("component " << s);
        CHECK(record.num_points() > 1000);
    }
}


TEST_CASE("K-NET parse of the Tsukidate MYG004 EW component") {
    auto path = eq_dir() / "Japan2011" / "Tsukidate-MYG004" / "MYG0041103111446.EW";
    if (!std::filesystem::exists(path)) {
        MESSAGE("record not found, no checks run: " << path.string());
        return;
    }

    auto record = fall_n::bc::GroundMotionRecord::from_knet(path, 0.01);

    CHECK(record.num_points() > 1000);
    // Strong motion
    CHECK(record.pga() > 10.0);
}


TEST_CASE("COSMOS V2 parse of the Chile 2010 Angol record") {
    auto path = eq_dir() / "Chile2010" / "angol1002271.v2";
    if (!std::filesystem::exists(path)) {
        MESSAGE("record not found, no checks run: " << path.string());
        return;
    }

    // scale = 0.01 → cm/s² → m/s²
    auto record = fall_n::bc::GroundMotionRecord::from_cosmos_v2(path, 0.01);

    // Header: 18001 points, dt = 0.010 s, duration ≈ 180 s
    CHECK(std::abs(record.dt() - 0.01) < 1e-6);
    CHECK(record.num_points() == 18001);
    CHECK(std::abs(record.duration() - 180.0) < 0.02);
    // Header: PEAK ACCELERATION = 683.735 cm/s² → 6.84 m/s²
    CHECK(std::abs(record.pga() - 6.84) < 0.5);
}


TEST_CASE("trim extracts a time window from El Centro") {
    auto path = eq_dir() / "el_centro_1940_ns.dat";
    auto record = fall_n::bc::GroundMotionRecord::from_file(path, 1.0);

    auto trimmed = record.trim(2.0, 8.0);

    // Trimmed duration ≈ 6.0 s
    CHECK(std::abs(trimmed.duration() - 6.0) < 0.05);
    // The trimmed record starts at t = 0.
    CHECK(std::abs(trimmed.times().front()) < 1e-10);
    // dt is preserved.
    CHECK(std::abs(trimmed.dt() - record.dt()) < 1e-6);
    // Fewer points than the original
    CHECK(trimmed.num_points() < record.num_points());
    CHECK(trimmed.num_points() > 100);
}


TEST_CASE("trim edge cases") {
    auto record = fall_n::bc::GroundMotionRecord::from_vectors(
        {0.0, 1.0, 2.0, 3.0, 4.0},
        {1.0, 2.0, 3.0, 4.0, 5.0},
        "test");

    // The full range keeps all points.
    auto full = record.trim(0.0, 4.0);
    CHECK(full.num_points() == 5);

    // Middle window
    auto mid = record.trim(1.0, 3.0);
    CHECK(mid.num_points() == 3);
    CHECK(std::abs(mid.times().front()) < 1e-10);
    CHECK(std::abs(mid.duration() - 2.0) < 1e-10);
    CHECK(std::abs(mid.accelerations().front() - 2.0) < 1e-10);

    // An inverted range throws.
    CHECK_THROWS_AS(static_cast<void>(record.trim(3.0, 1.0)), std::invalid_argument);
}


TEST_CASE("from_auto detects the record format") {
    // Two-column → from_file
    auto path_tc = eq_dir() / "el_centro_1940_ns.dat";
    auto rec_tc = fall_n::bc::GroundMotionRecord::from_auto(path_tc, 1.0);
    CHECK(rec_tc.num_points() > 100);

    // K-NET → detected by "Origin Time"
    auto path_knet = eq_dir() / "Japan2011" / "Shiogama-MYG012" / "MYG0121103111446.EW";
    if (std::filesystem::exists(path_knet)) {
        auto rec_knet = fall_n::bc::GroundMotionRecord::from_auto(path_knet, 0.01);
        CHECK(rec_knet.num_points() > 1000);
        CHECK(std::abs(rec_knet.dt() - 0.01) < 1e-6);
    } else {
        MESSAGE("K-NET record not found, its checks not run");
    }

    // COSMOS V2 → detected by "CORRECTED ACCELEROGRAM"
    auto path_cos = eq_dir() / "Chile2010" / "angol1002271.v2";
    if (std::filesystem::exists(path_cos)) {
        auto rec_cos = fall_n::bc::GroundMotionRecord::from_auto(path_cos, 0.01);
        CHECK(rec_cos.num_points() > 1000);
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

    auto record = fall_n::bc::GroundMotionRecord::from_knet(path, 0.01);

    // The most intense 30 s window
    auto trimmed = record.trim(50.0, 80.0);

    auto tf = trimmed.as_time_function();

    // Zero before and after the record
    CHECK(std::abs(tf(-1.0)) < 1e-10);
    CHECK(std::abs(tf(trimmed.duration() + 2.0)) < 1e-10);
    // Matches the record at a data point
    CHECK(std::abs(tf(0.0) - trimmed.accelerations()[0]) < 1e-6);
    CHECK(std::abs(trimmed.duration() - 30.0) < 0.1);
}
