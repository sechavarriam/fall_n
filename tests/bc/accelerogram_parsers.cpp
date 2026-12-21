// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The K-NET, COSMOS V2 and two-column readers of bc::Accelerogram, format detection and trim(),
// on synthetic records of a known sine.
//
// tests/data/records/ holds a K-NET and a COSMOS V2 file written by make_records.py (see the
// README there); the two-column record is written at run time (tests/support/records.hh).
// Each reader is checked sample by sample against the sine the file was made from. Recorded
// ground motions are read by bc.accelerogram_records, which carries the label `data`.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <ranges>
#include <vector>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/bc/Accelerogram.hh>
#include "paths.hh"
#include "records.hh"

namespace {

constexpr double two_pi = 2.0 * std::numbers::pi;

// The K-NET file: 100 sin(2 pi 6.25 t) gal plus -2000 counts, 64 samples at 100 Hz, counts
// rounded to q = 3920/6182761 gal.
constexpr double knet_amplitude = 100.0;
constexpr double knet_frequency = 6.25;
constexpr double knet_dt = 0.01;
constexpr std::size_t knet_samples = 64;
constexpr double knet_offset_counts = -2000.0;
constexpr double knet_count = 3920.0 / 6182761.0; // gal per count
constexpr double knet_header_peak = 100.000;      // "Max. Acc. (gal)" of the header

// The COSMOS file: 250 sin(2 pi 5 t) cm/s^2, 50 samples at 0.01 s, printed with three decimals.
constexpr double cosmos_amplitude = 250.0;
constexpr double cosmos_frequency = 5.0;
constexpr double cosmos_dt = 0.01;
constexpr std::size_t cosmos_samples = 50;
constexpr double cosmos_print = 5.0e-4; // half a unit of the third decimal

// Rounding in the file is the only gap between a sample and the sine; the factor leaves room
// for the round-off of evaluating the sine.
constexpr double slack = 1.0 + 1.0e-9;

double knet_sine(double t)
{
    return knet_amplitude * std::sin(two_pi * knet_frequency * t);
}
double cosmos_sine(double t)
{
    return cosmos_amplitude * std::sin(two_pi * cosmos_frequency * t);
}

std::filesystem::path knet_file()
{
    return fall_n::test::data("records/knet_sine.EW");
}
std::filesystem::path cosmos_file()
{
    return fall_n::test::data("records/cosmos_sine.v2");
}

// Largest |values[i] - scale f(times[i])| of a record.
template <class F>
double worst_gap(const fall_n::bc::Accelerogram& record, F&& f, double scale = 1.0)
{
    double worst = 0.0;
    for (std::size_t i = 0; i < record.num_samples(); ++i) {
        worst = std::max(worst, std::abs(record.values()[i] - scale * f(record.times()[i])));
    }
    return worst;
}

} // namespace

TEST_CASE("the K-NET reader returns the counts times the scale factor of the header")
{
    REQUIRE(std::filesystem::exists(knet_file()));
    const auto record = fall_n::bc::Accelerogram::from_knet(knet_file(), {.scale = 1.0});

    CHECK(record.name() == "knet_sine");
    REQUIRE(record.num_samples() == knet_samples);
    CHECK(record.dt() == knet_dt);
    for (std::size_t i = 0; i < knet_samples; ++i) {
        const double t = knet_dt * static_cast<double>(i);
        CHECK(record.times()[i] == doctest::Approx(t).epsilon(1e-15));
    }

    // Without a baseline the counts keep their offset: each sample is the sine plus the
    // offset, up to half a count of rounding.
    const double gap =
        worst_gap(record, [](double t) { return knet_offset_counts * knet_count + knet_sine(t); });
    INFO("largest gap to the sine " << gap << " gal, half a count " << 0.5 * knet_count);
    CHECK(gap <= 0.5 * knet_count * slack);
}

TEST_CASE("the K-NET baselines remove the offset of the counts")
{
    const auto whole = fall_n::bc::Accelerogram::from_knet(
        knet_file(), {.scale = 1.0, .baseline = fall_n::bc::KnetBaseline::record});
    // The record holds four whole periods, so the offset is the mean of the counts.
    const double gap = worst_gap(whole, knet_sine);
    INFO("largest gap to the sine " << gap << " gal");
    CHECK(gap <= 0.5 * knet_count * slack);
    // NIED prints the peak after removing the mean of the record, to 0.001 gal.
    CHECK(std::abs(whole.pga() - knet_header_peak) <= 5.0e-4);

    // A pre-event window of one period (16 samples) holds the same mean.
    const auto pre_event = fall_n::bc::Accelerogram::from_knet(
        knet_file(),
        {.scale = 1.0, .baseline = fall_n::bc::KnetBaseline::pre_event, .pre_event = 0.16});
    REQUIRE(pre_event.num_samples() == whole.num_samples());
    for (std::size_t i = 0; i < whole.num_samples(); ++i) {
        CHECK(std::abs(pre_event.values()[i] - whole.values()[i]) <= 1e-9);
    }

    CHECK_THROWS_KIND(
        static_cast<void>(fall_n::bc::Accelerogram::from_knet(
            knet_file(), {.baseline = fall_n::bc::KnetBaseline::pre_event, .pre_event = 0.0})),
        fall_n::ErrorKind::input);
}

TEST_CASE("the K-NET reader rejects a header value that is not a number")
{
    // The header of knet_sine.EW with one value replaced: a sampling frequency or a scale
    // factor that std::stod cannot read is an input error, not a std::invalid_argument.
    const auto write_header = [](const char* name, const char* freq, const char* scale) {
        const auto path = fall_n::test::out_dir("bc.accelerogram_parsers") / name;
        std::ofstream out{path};
        out << "Origin Time       2000/01/01 00:00:00\n"
            << "Lat.              0.0\nLong.             0.0\nDepth. (km)       0\n"
            << "Mag.              0.0\nStation Code      SYN000\nStation Lat.      0.0000\n"
            << "Station Long.     0.0000\nStation Height(m) 0\n"
            << "Record Time       2000/01/01 00:00:00\n"
            << "Sampling Freq(Hz) " << freq << "\nDuration Time(s)  1\nDir.              E-W\n"
            << "Scale Factor      " << scale << "\nMax. Acc. (gal)   100.000\n"
            << "Last Correction   2000/01/01 00:00:00\nMemo.             \n"
            << "   -2000    58358   109527   143718   155723   143718   109527    58358\n";
        return path;
    };
    CHECK_THROWS_KIND(static_cast<void>(fall_n::bc::Accelerogram::from_knet(
                          write_header("bad_freq.EW", "fastHz", "3920(gal)/6182761"))),
                      fall_n::ErrorKind::input);
    CHECK_THROWS_KIND(static_cast<void>(fall_n::bc::Accelerogram::from_knet(
                          write_header("bad_scale.EW", "100Hz", "3920(gal)/x6182761"))),
                      fall_n::ErrorKind::input);
    CHECK_THROWS_KIND(static_cast<void>(fall_n::bc::Accelerogram::from_knet(
                          write_header("huge_scale.EW", "100Hz", "1e999(gal)/6182761"))),
                      fall_n::ErrorKind::input);
}

TEST_CASE("the K-NET reader turns gal into m/s^2 by default")
{
    const auto gal = fall_n::bc::Accelerogram::from_knet(knet_file(), {.scale = 1.0});
    const auto by_default = fall_n::bc::Accelerogram::from_knet(knet_file());
    const auto by_scale = fall_n::bc::Accelerogram::from_knet(knet_file(), 0.01);
    REQUIRE(by_default.num_samples() == gal.num_samples());
    CHECK(std::ranges::equal(by_default.values(), by_scale.values()));
    for (std::size_t i = 0; i < gal.num_samples(); ++i) {
        CHECK(by_default.values()[i] == doctest::Approx(0.01 * gal.values()[i]).epsilon(1e-15));
    }
}

TEST_CASE("the COSMOS V2 reader returns the acceleration block")
{
    REQUIRE(std::filesystem::exists(cosmos_file()));
    const auto record = fall_n::bc::Accelerogram::from_cosmos(cosmos_file(), 1.0);

    CHECK(record.name() == "cosmos_sine");
    // The header line that counts the points without " AT dt" is passed over, and reading
    // stops at the velocity block.
    REQUIRE(record.num_samples() == cosmos_samples);
    CHECK(record.dt() == cosmos_dt);
    CHECK(record.duration() == doctest::Approx(0.49).epsilon(1e-15));

    const double gap = worst_gap(record, cosmos_sine);
    INFO("largest gap to the sine " << gap << " cm/s^2");
    CHECK(gap <= cosmos_print * slack);
    CHECK(record.pga() == cosmos_amplitude);
    CHECK(record.pga_time() == doctest::Approx(0.05).epsilon(1e-15));

    // The default scale 0.01 turns cm/s^2 into m/s^2.
    const auto metres = fall_n::bc::Accelerogram::from_cosmos(cosmos_file());
    CHECK(worst_gap(metres, cosmos_sine, 0.01) <= 0.01 * cosmos_print * slack);
}

TEST_CASE("from_auto picks the reader from the first line and scales by one")
{
    // K-NET is told by "Origin Time". from_auto keeps the values in gal, where from_knet turns
    // them into m/s^2 by default.
    const auto knet = fall_n::bc::Accelerogram::from_auto(knet_file());
    CHECK(std::ranges::equal(knet.values(),
                             fall_n::bc::Accelerogram::from_knet(knet_file(), 1.0).values()));
    const auto knet_default = fall_n::bc::Accelerogram::from_knet(knet_file());
    CHECK(knet.values()[4] == doctest::Approx(100.0 * knet_default.values()[4]).epsilon(1e-15));

    // COSMOS V2 is told by "CORRECTED ACCELEROGRAM".
    const auto cosmos = fall_n::bc::Accelerogram::from_auto(cosmos_file());
    const auto cosmos_unscaled = fall_n::bc::Accelerogram::from_cosmos(cosmos_file(), 1.0);
    CHECK(std::ranges::equal(cosmos.values(), cosmos_unscaled.values()));

    // Anything else is read as two columns.
    const auto synthetic = fall_n::test::two_column_record(
        fall_n::test::out_dir("bc.accelerogram_parsers") / "two_column.dat");
    const auto columns = fall_n::bc::Accelerogram::from_auto(synthetic.path);
    CHECK(std::ranges::equal(columns.values(), synthetic.a));
    CHECK(std::ranges::equal(columns.times(), synthetic.t));
}

TEST_CASE("trim extracts a time window from a two-column record")
{
    const auto synthetic = fall_n::test::two_column_record(
        fall_n::test::out_dir("bc.accelerogram_parsers") / "two_column.dat");
    const auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 1.0);

    const auto trimmed = record.trim(2.0, 8.0);

    // Samples 100 to 400 of the 0.02 s grid, shifted to start at t = 0.
    REQUIRE(trimmed.num_samples() == 301);
    CHECK(std::abs(trimmed.duration() - 6.0) < 1e-12);
    CHECK(std::abs(trimmed.times().front()) < 1e-12);
    CHECK(std::abs(trimmed.dt() - record.dt()) < 1e-12);
    CHECK(trimmed.values().front() == synthetic.a[100]);
    CHECK(trimmed.values().back() == synthetic.a[400]);
}

TEST_CASE("trim edge cases")
{
    const auto record = fall_n::bc::Accelerogram::from_vectors({0.0, 1.0, 2.0, 3.0, 4.0},
                                                               {1.0, 2.0, 3.0, 4.0, 5.0}, "test");

    // The full range keeps all points.
    const auto full = record.trim(0.0, 4.0);
    CHECK(full.num_samples() == 5);

    // Middle window
    const auto mid = record.trim(1.0, 3.0);
    CHECK(mid.num_samples() == 3);
    CHECK(std::abs(mid.times().front()) < 1e-10);
    CHECK(std::abs(mid.duration() - 2.0) < 1e-10);
    CHECK(std::abs(mid.values().front() - 2.0) < 1e-10);

    // An inverted range throws.
    CHECK_THROWS_KIND(static_cast<void>(record.trim(3.0, 1.0)), fall_n::ErrorKind::input);
}

TEST_CASE("a trimmed K-NET record as a time function")
{
    const auto record = fall_n::bc::Accelerogram::from_knet(
        knet_file(), {.scale = 1.0, .baseline = fall_n::bc::KnetBaseline::record});
    const auto trimmed = record.trim(0.16, 0.48);
    REQUIRE(trimmed.num_samples() == 33);
    const auto tf = trimmed.as_time_function();

    // Zero before and after the record, and the samples on the record.
    CHECK(tf(-1.0) == 0.0);
    CHECK(tf(trimmed.duration() + 2.0) == 0.0);
    for (std::size_t i = 0; i < trimmed.num_samples(); ++i) {
        CHECK(tf(trimmed.times()[i]) == doctest::Approx(trimmed.values()[i]).epsilon(1e-12));
    }
    // The crest of the second period, at t = 0.20 s, is 0.04 s into the window.
    CHECK(std::abs(tf(0.04) - knet_amplitude) <= 0.5 * knet_count * slack);
}
