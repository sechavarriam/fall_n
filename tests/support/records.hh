#pragma once

/// \file
/// Synthetic accelerograms that the record tests write at run time, so that no recorded
/// ground motion has to ship with the repository. `two_column_record` writes a known pulse in
/// the two-column format that bc::Accelerogram::from_file reads.

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <vector>

namespace fall_n::test {

/// A synthetic record as written to disk, with the values the file holds.
struct SyntheticRecord {
    std::filesystem::path path;  ///< file written in the working directory
    std::vector<double> t;       ///< sample times t_i [s]
    std::vector<double> a;       ///< accelerations a_i as written (8 decimals) [g]
    double pga = 0.0;            ///< max_i |a_i| [g]
    double pga_time = 0.0;       ///< t_i of the first sample where |a_i| is largest [s]
    double dt = 0.0;             ///< sampling step [s]
};

/// Writes a(t) = 0.3 sin(2π f t) exp(−((t − t_c)/w)²) with f = 1.25 Hz, t_c = 4.8 s and
/// w = 1.5 s, sampled at dt = 0.02 s for 0 ≤ t ≤ 10 s (501 samples), one "t a" pair per line.
///
/// The file goes to `name` in the working directory, which CTest sets to the build directory.
/// The returned values are read back from the formatted text, so they equal what a parser of
/// the file must return.
///
/// \param name  file name, relative to the working directory
/// \return the path and the samples of the written record
inline SyntheticRecord two_column_record(const std::string& name = "synthetic_two_column.dat")
{
    SyntheticRecord r;
    r.path = std::filesystem::path{name};
    r.dt = 0.02;
    std::ofstream out{r.path};
    out << "# synthetic pulse: 0.3 sin(2 pi 1.25 t) exp(-((t - 4.8)/1.5)^2) [g]\n";
    char time_text[32];
    char value_text[32];
    for (int i = 0; i <= 500; ++i) {
        const double t = r.dt * i;
        const double s = (t - 4.8) / 1.5;
        const double a = 0.3 * std::sin(2.0 * std::numbers::pi * 1.25 * t) * std::exp(-s * s);
        std::snprintf(time_text, sizeof time_text, "%.6f", t);
        std::snprintf(value_text, sizeof value_text, "%.8f", a);
        out << time_text << ' ' << value_text << '\n';
        r.t.push_back(std::stod(time_text));
        r.a.push_back(std::stod(value_text));
        if (std::abs(r.a.back()) > r.pga) {
            r.pga = std::abs(r.a.back());
            r.pga_time = r.t.back();
        }
    }
    return r;
}

}  // namespace fall_n::test
