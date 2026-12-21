// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests bc::Accelerogram and the ground-motion boundary condition it drives.
//
// The record cases write a synthetic two-column pulse (tests/support/records.hh) in the output
// directory of the test.

#include <cmath>
#include <filesystem>
#include <utility>
#include <vector>

#include "doctest.h"

#include <fall_n/bc/Accelerogram.hh>
#include <fall_n/bc/Pattern.hh>
#include "paths.hh"
#include "records.hh"

namespace {

std::filesystem::path pulse_file()
{
    return fall_n::test::out_dir("bc.accelerogram") / "two_column.dat";
}

} // namespace

TEST_CASE("Accelerogram parses a two-column file")
{
    const auto synthetic = fall_n::test::two_column_record(pulse_file());
    auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 1.0);

    INFO("PGA = " << record.pga() << " g at t = " << record.pga_time() << " s ("
                  << record.num_samples() << " points)");
    CHECK(record.num_samples() == synthetic.a.size());
    CHECK(std::abs(record.dt() - synthetic.dt) < 1e-12);
    CHECK(std::abs(record.duration() - 10.0) < 1e-12);
    CHECK(std::abs(record.pga() - synthetic.pga) < 1e-12);
    CHECK(std::abs(record.pga_time() - synthetic.pga_time) < 1e-12);
}

TEST_CASE("Accelerogram time function is piecewise linear")
{
    auto record =
        fall_n::bc::Accelerogram::from_vectors({0.0, 1.0, 2.0}, {0.0, 5.0, -3.0}, "test_record");

    auto tf = record.as_time_function();

    CHECK(std::abs(tf(0.0)) < 1e-10);
    CHECK(std::abs(tf(1.0) - 5.0) < 1e-10);
    CHECK(std::abs(tf(2.0) + 3.0) < 1e-10);
    CHECK(std::abs(tf(0.5) - 2.5) < 1e-10);
    // Zero past the end of the record.
    CHECK(std::abs(tf(3.0)) < 1e-10);
}

TEST_CASE("Accelerogram scale factor converts g to m/s^2")
{
    const auto synthetic = fall_n::test::two_column_record(pulse_file());
    auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 9.81);
    INFO("PGA (scaled) = " << record.pga() << " m/s^2");
    CHECK(std::abs(record.pga() - 9.81 * synthetic.pga) < 1e-12);
}

TEST_CASE("ground motion from file enters a bc::Pattern")
{
    const auto synthetic = fall_n::test::two_column_record(pulse_file());
    const auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 9.81);
    fall_n::bc::UniformExcitation gm{0, record.as_time_function()};

    CHECK(gm.axis == 0);
    CHECK(gm.acceleration != nullptr);

    // At the time of the peak the excitation returns the scaled peak.
    double a_peak = gm.acceleration(synthetic.pga_time);
    INFO("a(" << synthetic.pga_time << ") = " << a_peak << " m/s^2");
    CHECK(std::abs(std::abs(a_peak) - 9.81 * synthetic.pga) < 1e-9);

    fall_n::bc::Pattern<3> bcs;
    bcs.add_excitation(std::move(gm));
    CHECK(bcs.has_excitation());
    CHECK(bcs.excitations().size() == 1);
}
