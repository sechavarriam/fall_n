// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Recorded ground acceleration, bc::Accelerogram: samples (t_i, a_i) read from a two-column or
/// a single-column text file, from a K-NET file of the NIED strong-motion networks
/// [NIED_KNET_KIKNET] or from a COSMOS Volume 2 record, or built from vectors. trim cuts a
/// time window and as_time_function gives the history of a UniformExcitation. Each reader
/// multiplies the file values by a scale factor, the only unit conversion of this file.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <regex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/bc/Pattern.hh> // TimeFunction, piecewise_linear

namespace fall_n::bc {

/// How from_knet removes the constant offset that K-NET and KiK-net counts carry.
enum class KnetBaseline {
    none,      ///< keep the counts as they are (default)
    pre_event, ///< subtract the mean of the first KnetOptions::pre_event seconds
    record,    ///< subtract the mean of the whole record, the convention of the NIED header
               ///< value "Max. Acc."
};

/// Options of Accelerogram::from_knet.
struct KnetOptions {
    /// Factor from gal to the acceleration unit of the model [-]; 0.01 gives m/s².
    double scale = 0.01;
    /// Offset removal; none by default.
    KnetBaseline baseline = KnetBaseline::none;
    /// Length of the leading window whose mean is the offset, for KnetBaseline::pre_event [T].
    /// The first seconds of a K-NET file precede the arrival of the P wave.
    double pre_event = 5.0;
};

/// Sampled ground acceleration history: the times t_i, the accelerations a_i = a_g(t_i) and a
/// name.
///
/// The times are in the time unit of the source [T], seconds in K-NET and COSMOS files. The
/// accelerations are the source values multiplied by the scale factor of the factory [L/T²],
/// so the caller chooses their unit through that factor. The library imposes no unit system:
/// a record in g becomes m/s² with scale 9.81, and a record in cm/s² (gal) with scale 0.01.
///
/// Every factory returns at least two samples, with one time per value. The readers that
/// generate the times (from_single_column, from_knet, from_cosmos) start at t = 0 with a
/// constant step. from_file and from_vectors keep the given times, unchecked for order and
/// spacing.
///
/// Known limitation: the class is default-constructible, and a default record is empty. Its
/// duration, pga_time and as_time_function then read an element of an empty vector. Records
/// should come from the factories only.
///
/// \code
/// // "t a" lines with a in g; the scale 9.81 gives a record in m/s²
/// auto record = fall_n::bc::Accelerogram::from_file("record.dat", 9.81);
/// auto window = record.trim(2.0, 8.0);  // the 6 s from t = 2 s, shifted to start at 0
/// pattern.add_excitation({.axis = 0, .acceleration = window.as_time_function()});
/// \endcode
class Accelerogram {
public:
    /// Sample times t_i [T], in the order of the source. The view is valid while the record
    /// lives and is not assigned to.
    [[nodiscard]] std::span<const double> times() const noexcept { return times_; }
    /// Ground accelerations a_i = a_g(t_i) [L/T²]: the source values times the scale factor of
    /// the factory. Entry i belongs to times()[i].
    [[nodiscard]] std::span<const double> values() const noexcept { return values_; }
    /// Sampling interval Δt [T] as the source gives it: the dt argument of from_single_column,
    /// 1/f_s for K-NET and the step of the COSMOS data header. from_file, from_vectors and
    /// trim take t_1 − t_0 and do not check that the other intervals match. The class itself
    /// interpolates on times() and does not use dt.
    [[nodiscard]] double dt() const noexcept { return dt_; }
    /// Time of the last sample [T], times().back(). It is measured from t = 0, not from the
    /// first sample, so it is the length of the record when the record starts at t = 0.
    /// \pre the record holds a sample (true for every factory result; not checked)
    [[nodiscard]] double duration() const noexcept { return times_.back(); }
    /// Number of samples n, the size of times() and of values() [-].
    [[nodiscard]] std::size_t num_samples() const noexcept { return times_.size(); }
    /// Label of the record: the file stem for the readers, the given name for from_vectors,
    /// and the name of the source with the suffix _trim for trim.
    [[nodiscard]] const std::string& name() const noexcept { return name_; }

    /// Peak ground acceleration, PGA = max_i |a_i| [L/T²], in the unit of values().
    ///
    /// \return the peak, or 0 for an empty record
    [[nodiscard]] double pga() const noexcept
    {
        double peak = 0.0;
        for (double a : values_)
            peak = std::max(peak, std::abs(a));
        return peak;
    }

    /// Time of the peak ground acceleration [T]: t_i of the first sample where |a_i| is largest.
    ///
    /// When every a_i is zero it returns times()[0].
    ///
    /// \pre the record holds a sample (true for every factory result; not checked)
    [[nodiscard]] double pga_time() const noexcept
    {
        double peak = 0.0;
        std::size_t idx = 0;
        for (std::size_t i = 0; i < values_.size(); ++i) {
            if (std::abs(values_[i]) > peak) {
                peak = std::abs(values_[i]);
                idx = i;
            }
        }
        return times_[idx];
    }

    /// Piecewise-linear interpolant of the samples, the history for
    /// UniformExcitation::acceleration [L/T²].
    ///
    /// Between t_0 and t_last it interpolates the samples linearly. Outside the record it ramps
    /// linearly to zero and stays there. Before the record the ramp runs from (0, 0), or from
    /// (−1, 0) when t_0 ≤ 10⁻¹², up to the first sample; the tolerance 10⁻¹² [T] reads a first
    /// time within round-off of zero as zero. After the record the ramp falls from the last
    /// sample to (t_last + 1, 0), so a record in seconds fades out over one second instead of
    /// ending with a jump.
    ///
    /// \return the interpolant, which owns a copy of the samples (see piecewise_linear)
    /// \pre the record holds a sample and t_0 > −1 (not checked). The readers that generate
    ///      the times start at t_0 = 0.
    [[nodiscard]] TimeFunction as_time_function() const
    {
        std::vector<std::pair<double, double>> data;
        data.reserve(times_.size() + 2);

        // Zero before the record begins
        if (times_.front() > 1e-12)
            data.emplace_back(0.0, 0.0);
        else
            data.emplace_back(-1.0, 0.0);

        for (std::size_t i = 0; i < times_.size(); ++i)
            data.emplace_back(times_[i], values_[i]);

        // Linear decay to zero over one time unit after the record ends
        data.emplace_back(times_.back() + 1.0, 0.0);

        return piecewise_linear(std::move(data));
    }

    // ── Post-processing ─────────────────────────────────────────────

    /// Time window [t_start, t_end] of the record, shifted so that t_start becomes t = 0.
    ///
    /// Keeps the samples with t_start − 10⁻¹² ≤ t_i ≤ t_end + 10⁻¹² and gives them the times
    /// t_i − t_start; the tolerance 10⁻¹² [T] keeps a sample whose time differs from an end by
    /// round-off. The first kept sample is at t = 0 only when t_start is a sample time, and
    /// otherwise less than one interval after 0. The accelerations are copied unchanged, with
    /// no taper at the cuts. The result takes dt from its first two samples and the name of
    /// this record with the suffix _trim.
    ///
    /// This member windows a record. The private static strip(std::string_view) trims blanks
    /// from a line of text.
    ///
    /// \param t_start  start of the window [T]
    /// \param t_end    end of the window [T], greater than t_start
    /// \return the windowed record
    /// \throws fall_n::Error of kind input if t_start ≥ t_end
    /// \throws fall_n::Error of kind input if fewer than two samples fall in the window
    [[nodiscard]] Accelerogram trim(double t_start, double t_end) const
    {
        if (t_start >= t_end)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::trim: t_start must be < t_end"};

        Accelerogram rec;
        rec.name_ = name_ + "_trim";

        for (std::size_t i = 0; i < times_.size(); ++i) {
            if (times_[i] >= t_start - 1e-12 && times_[i] <= t_end + 1e-12) {
                rec.times_.push_back(times_[i] - t_start);
                rec.values_.push_back(values_[i]);
            }
        }

        if (rec.times_.size() < 2)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::trim: fewer than 2 points in window [" +
                            std::to_string(t_start) + ", " + std::to_string(t_end) + "]"};

        rec.dt_ = rec.times_[1] - rec.times_[0];
        return rec;
    }

    /// Reads a two-column text file, one sample "t a" per line.
    ///
    /// Blanks around a line are ignored, and so are empty lines and lines that start with '#'.
    /// A line is a sample when its first two whitespace-separated fields parse as numbers; any
    /// further field is ignored. A line that does not parse, such as a header, a line with
    /// comma-separated values or a number with a leading '+' (which std::from_chars rejects), is
    /// skipped without notice. The times are kept as read.
    ///
    /// \param path   the file; opened for reading
    /// \param scale  factor applied to every acceleration [-], 1 by default; 9.81 turns g into
    ///               m/s² and 0.01 turns cm/s² into m/s²
    /// \return the record, named after the file stem, with dt = t_1 − t_0
    /// \throws fall_n::Error of kind io if the file cannot be opened, and of kind input if it
    ///         holds fewer than two samples
    [[nodiscard]] static Accelerogram from_file(const std::filesystem::path& path,
                                                double scale = 1.0)
    {
        std::ifstream ifs(path);
        if (!ifs.is_open())
            throw Error{ErrorKind::io,
                        "fall_n::bc::Accelerogram::from_file: cannot open '" + path.string() + "'"};

        Accelerogram rec;
        rec.name_ = path.stem().string();

        std::string line;
        while (std::getline(ifs, line)) {
            // Skip comments and blank lines
            auto sv = strip(line);
            if (sv.empty() || sv.front() == '#')
                continue;

            double t = 0.0, a = 0.0;
            if (!parse_two_columns(sv, t, a))
                continue; // skip malformed lines

            rec.times_.push_back(t);
            rec.values_.push_back(a * scale);
        }

        if (rec.times_.size() < 2)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::from_file: need ≥ 2 data points in '" +
                            path.string() + "', got " + std::to_string(rec.times_.size())};

        rec.dt_ = rec.times_[1] - rec.times_[0];
        return rec;
    }

    /// Reads a text file of accelerations, one per line, sampled at a constant interval dt.
    ///
    /// Empty lines and lines that start with '#' are ignored, and so is any text after the
    /// first number of a line. A line whose first field does not parse is skipped. Sample i gets
    /// the time t_i = i dt, accumulated by repeated addition of dt.
    ///
    /// \param path   the file; opened for reading
    /// \param dt     sampling interval [T], positive (not checked)
    /// \param scale  factor applied to every acceleration [-], 1 by default
    /// \return the record, named after the file stem
    /// \throws fall_n::Error of kind io if the file cannot be opened, and of kind input if it
    ///         holds fewer than two samples
    [[nodiscard]] static Accelerogram
    from_single_column(const std::filesystem::path& path, double dt, double scale = 1.0)
    {
        std::ifstream ifs(path);
        if (!ifs.is_open())
            throw Error{ErrorKind::io,
                        "fall_n::bc::Accelerogram::from_single_column: cannot open '" +
                            path.string() + "'"};

        Accelerogram rec;
        rec.name_ = path.stem().string();
        rec.dt_ = dt;

        std::string line;
        double t = 0.0;
        while (std::getline(ifs, line)) {
            auto sv = strip(line);
            if (sv.empty() || sv.front() == '#')
                continue;

            double a = 0.0;
            auto res = std::from_chars(sv.data(), sv.data() + sv.size(), a);
            if (res.ec != std::errc{})
                continue;

            rec.times_.push_back(t);
            rec.values_.push_back(a * scale);
            t += dt;
        }

        if (rec.times_.size() < 2)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::from_single_column: need ≥ 2 data points, got " +
                            std::to_string(rec.times_.size())};

        return rec;
    }

    /// Reads a K-NET or KiK-net ASCII file of the NIED strong-motion networks [NIED_KNET_KIKNET].
    ///
    /// The first 17 lines are the header, of "key  value" lines. Two keys are read. "Sampling
    /// Freq(Hz)", for example 100Hz, gives the interval Δt = 1/f_s. "Scale Factor", for example
    /// 3920(gal)/6182761, gives the acceleration of one count in gal (cm/s²), the numerator
    /// over the denominator. Every integer token after the header is a count c_i, eight per
    /// line in the format. Sample i gets t_i = i Δt and a_i = scale · c_i · numerator/denominator.
    ///
    /// The counts carry a constant offset, which the reader keeps by default. With
    /// KnetBaseline::pre_event it subtracts the mean of the first options.pre_event seconds,
    /// the usual estimate of that offset (Boore and Bommer, Processing of strong-motion
    /// accelerograms, 2005); with KnetBaseline::record it subtracts the mean of the whole
    /// record, which reproduces the "Max. Acc." value of the NIED header to its printed
    /// precision.
    ///
    /// \param path     the file; opened for reading
    /// \param options  unit scale, offset removal and pre-event window
    /// \return the record, named after the file stem, with dt = Δt
    /// \throws fall_n::Error of kind io if the file cannot be opened, and of kind input if no
    ///         positive sampling frequency is found, if no "Scale Factor" line with a nonzero
    ///         numerator and denominator is found, or if fewer than two samples are read
    /// \throws fall_n::Error of kind input if options.pre_event is not positive with
    ///         KnetBaseline::pre_event, or if the value of "Sampling Freq(Hz)" or "Scale Factor"
    ///         does not start with a number in the range of double
    [[nodiscard]] static Accelerogram from_knet(const std::filesystem::path& path,
                                                KnetOptions options = {})
    {
        const double scale = options.scale;
        if (options.baseline == KnetBaseline::pre_event && !(options.pre_event > 0.0))
            throw Error{
                ErrorKind::input,
                "fall_n::bc::Accelerogram::from_knet: the pre-event window must be positive"};
        std::ifstream ifs(path);
        if (!ifs.is_open())
            throw Error{ErrorKind::io,
                        "fall_n::bc::Accelerogram::from_knet: cannot open '" + path.string() + "'"};

        Accelerogram rec;
        rec.name_ = path.stem().string();

        double sampling_hz = 0.0;
        double scale_num = 0.0;
        double scale_den = 1.0;

        // Parse the 17-line header
        std::string line;
        for (int h = 0; h < 17 && std::getline(ifs, line); ++h) {
            if (line.find("Sampling Freq") != std::string::npos) {
                // Format: "Sampling Freq(Hz) 100Hz"
                auto pos = line.find_last_of(' ');
                if (pos != std::string::npos) {
                    auto val = line.substr(pos + 1);
                    // Drop the trailing "Hz"
                    auto hz_pos = val.find("Hz");
                    if (hz_pos != std::string::npos)
                        val = val.substr(0, hz_pos);
                    sampling_hz = knet_number(val, "Sampling Freq(Hz)", path);
                }
            } else if (line.find("Scale Factor") != std::string::npos) {
                // Format: "Scale Factor      3920(gal)/6182761"
                auto pos = line.find_last_of(' ');
                if (pos != std::string::npos) {
                    auto val = line.substr(pos + 1);
                    // Parse "3920(gal)/6182761"
                    auto paren = val.find('(');
                    auto slash = val.find('/');
                    if (paren != std::string::npos && slash != std::string::npos) {
                        scale_num = knet_number(val.substr(0, paren), "Scale Factor", path);
                        scale_den = knet_number(val.substr(slash + 1), "Scale Factor", path);
                    }
                }
            }
        }

        if (sampling_hz <= 0.0)
            throw Error{
                ErrorKind::input,
                "fall_n::bc::Accelerogram::from_knet: could not parse Sampling Freq from '" +
                    path.string() + "'"};
        if (scale_num == 0.0 || scale_den == 0.0)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::from_knet: no valid Scale Factor line in '" +
                            path.string() + "'"};

        rec.dt_ = 1.0 / sampling_hz;
        const double gal_per_count = scale_num / scale_den; // gal per count

        // Parse the integer counts
        std::size_t sample_idx = 0;
        while (std::getline(ifs, line)) {
            auto sv = strip(line);
            if (sv.empty())
                continue;

            // Split at blanks and tabs
            std::size_t pos = 0;
            while (pos < sv.size()) {
                auto start = sv.find_first_not_of(" \t", pos);
                if (start == std::string_view::npos)
                    break;
                auto end = sv.find_first_of(" \t", start);
                if (end == std::string_view::npos)
                    end = sv.size();

                auto token = sv.substr(start, end - start);
                long long count = 0;
                auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), count);
                if (ec == std::errc{}) {
                    double a_gal = static_cast<double>(count) * gal_per_count;
                    rec.times_.push_back(rec.dt_ * static_cast<double>(sample_idx));
                    rec.values_.push_back(a_gal * scale);
                    ++sample_idx;
                }
                pos = end;
            }
        }

        if (rec.times_.size() < 2)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::from_knet: need ≥ 2 data points in '" +
                            path.string() + "'"};

        if (options.baseline != KnetBaseline::none) {
            std::size_t n = rec.values_.size();
            if (options.baseline == KnetBaseline::pre_event) {
                const auto window =
                    static_cast<std::size_t>(std::llround(options.pre_event / rec.dt_));
                n = std::clamp<std::size_t>(window, 1, rec.values_.size());
            }
            double offset = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                offset += rec.values_[i];
            offset /= static_cast<double>(n);
            for (double& a : rec.values_)
                a -= offset;
        }

        return rec;
    }

    /// Reads a K-NET or KiK-net file with the unit factor `scale` (gal to the model unit [-])
    /// and no offset removal; see from_knet(path, KnetOptions).
    [[nodiscard]] static Accelerogram from_knet(const std::filesystem::path& path, double scale)
    {
        return from_knet(path, KnetOptions{.scale = scale});
    }

    /// Reads the acceleration block of a COSMOS Volume 2 (V2) corrected record.
    ///
    /// A V2 file has a text header, an integer and a real parameter block, then one data block
    /// each for acceleration, velocity and displacement. The reader looks for the line that
    /// opens the acceleration block, such as "18001 POINTS OF ACCEL DATA EQUALLY SPACED AT
    /// 0.010 SEC.": a line that contains "POINTS OF" and "ACCEL", starts with a positive
    /// integer n and has a positive number Δt after " AT ". Header lines that count points of
    /// acceleration without " AT Δt" are passed over. The values come from the lines after it,
    /// read as fields 10 characters wide (Fortran 8F10.x) by parse_data_line. Reading
    /// stops after n values, at the next line that contains "POINTS OF" (the velocity block)
    /// or at the end of the file; a shorter block is accepted as it is. Sample i gets
    /// t_i = i Δt and a_i = scale · value_i.
    ///
    /// \param path   the file; opened for reading
    /// \param scale  factor from the unit of the file, usually cm/s², to the unit of the model
    ///               [-]; 0.01 by default, which turns cm/s² into m/s²
    /// \return the record, named after the file stem, with dt = Δt
    /// \throws fall_n::Error of kind io if the file cannot be opened, and of kind input if no
    ///         line opens an acceleration block or if fewer than two samples are read
    [[nodiscard]] static Accelerogram from_cosmos(const std::filesystem::path& path,
                                                  double scale = 0.01) // default: cm/s² → m/s²
    {
        std::ifstream ifs(path);
        if (!ifs.is_open())
            throw Error{ErrorKind::io, "fall_n::bc::Accelerogram::from_cosmos: cannot open '" +
                                           path.string() + "'"};

        Accelerogram rec;
        rec.name_ = path.stem().string();

        int npts = 0;
        double dt = 0.0;

        // Scan for the line that opens the acceleration block:
        //   "18001 POINTS OF ACCEL DATA EQUALLY SPACED AT 0.010 SEC."
        // The data follow it. An earlier header line may also contain "POINTS OF" and
        // "ACCEL" (e.g. "18001 POINTS OF INSTRUMENT- AND BASELINE-CORRECTED ACCEL..."),
        // so both npts and dt must parse from the same line.
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.find("POINTS OF") == std::string::npos)
                continue;
            if (line.find("ACCEL") == std::string::npos)
                continue;

            // Leading integer: the number of points
            auto sv = strip(line);
            int n = 0;
            auto [p1, ec1] = std::from_chars(sv.data(), sv.data() + sv.size(), n);
            if (ec1 != std::errc{} || n <= 0)
                continue; // not the opening line

            // Step dt from "... AT  dt  SEC"
            auto at_pos = line.find(" AT ");
            if (at_pos == std::string::npos)
                continue; // not the opening line

            auto after = line.substr(at_pos + 4);
            auto sv2 = strip(after);
            double val = 0.0;
            auto [p2, ec2] = std::from_chars(sv2.data(), sv2.data() + sv2.size(), val);
            if (ec2 != std::errc{} || val <= 0.0)
                continue; // dt does not parse

            npts = n;
            dt = val;
            break; // found the opening line; the data follow
        }

        if (npts == 0)
            throw Error{ErrorKind::input, "fall_n::bc::Accelerogram::from_cosmos: could not find "
                                          "accel data delimiter in '" +
                                              path.string() + "'"};
        if (dt <= 0.0)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::from_cosmos: could not parse dt "
                        "from delimiter in '" +
                            path.string() + "'"};

        rec.dt_ = dt;

        // Read the data lines that follow the opening line
        while (rec.values_.size() < static_cast<std::size_t>(npts) && std::getline(ifs, line)) {
            // Stop at the line that opens the next block (velocity)
            if (line.find("POINTS OF") != std::string::npos)
                break;
            parse_data_line(line, rec.values_, scale);
        }

        // Keep exactly npts values if the last line held more
        if (rec.values_.size() > static_cast<std::size_t>(npts))
            rec.values_.resize(static_cast<std::size_t>(npts));

        // Times t_i = i dt
        rec.times_.resize(rec.values_.size());
        for (std::size_t i = 0; i < rec.times_.size(); ++i)
            rec.times_[i] = static_cast<double>(i) * dt;

        if (rec.times_.size() < 2)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::from_cosmos: need ≥ 2 data points in '" +
                            path.string() + "'"};

        return rec;
    }

    /// Reads a record whose format is guessed from the first non-blank line of the file.
    ///
    /// A first line that contains "Origin Time" selects from_knet, one that contains
    /// "CORRECTED ACCELEROGRAM" selects from_cosmos, and any other line selects from_file.
    ///
    /// The default scale is 1, unlike the default 0.01 of from_knet and from_cosmos, so
    /// from_auto(path) keeps K-NET values in gal and COSMOS values in the unit of the file.
    /// Pass the scale that suits the format of the file.
    ///
    /// \param path   the file; opened to read its first line, then by the selected reader
    /// \param scale  factor passed to the selected reader [-], 1 by default
    /// \return the record that the selected reader returns
    /// \throws fall_n::Error of kind io if the file cannot be opened, and whatever the
    ///         selected reader throws
    [[nodiscard]] static Accelerogram from_auto(const std::filesystem::path& path,
                                                double scale = 1.0)
    {
        std::ifstream ifs(path);
        if (!ifs.is_open())
            throw Error{ErrorKind::io,
                        "fall_n::bc::Accelerogram::from_auto: cannot open '" + path.string() + "'"};

        // Read first non-empty line
        std::string first_line;
        while (std::getline(ifs, first_line)) {
            auto sv = strip(first_line);
            if (!sv.empty())
                break;
        }
        ifs.close();

        // K-NET: the first header line contains "Origin Time"
        if (first_line.find("Origin Time") != std::string::npos)
            return from_knet(path, scale);

        // COSMOS V2: the first header line contains "CORRECTED ACCELEROGRAM"
        if (first_line.find("CORRECTED ACCELEROGRAM") != std::string::npos)
            return from_cosmos(path, scale);

        // Default: two-column
        return from_file(path, scale);
    }

    /// Builds a record from given times and accelerations, without scaling.
    ///
    /// \param times   sample times t_i [T], ascending (not checked); moved into the record
    /// \param accels  ground accelerations a_i [L/T²], one per time; moved into the record
    /// \param name    label of the record, "custom" by default
    /// \return the record, with dt = t_1 − t_0
    /// \throws fall_n::Error of kind usage if the sizes differ, and of kind input if fewer than
    ///         two samples are given
    [[nodiscard]] static Accelerogram
    from_vectors(std::vector<double> times, std::vector<double> accels, std::string name = "custom")
    {
        if (times.size() != accels.size())
            throw Error{
                ErrorKind::usage,
                "fall_n::bc::Accelerogram::from_vectors: times and accels must have same size"};
        if (times.size() < 2)
            throw Error{ErrorKind::input,
                        "fall_n::bc::Accelerogram::from_vectors: need ≥ 2 data points"};

        Accelerogram rec;
        rec.name_ = std::move(name);
        rec.times_ = std::move(times);
        rec.values_ = std::move(accels);
        rec.dt_ = rec.times_[1] - rec.times_[0];
        return rec;
    }

private:
    std::vector<double> times_;  ///< sample times t_i [T]
    std::vector<double> values_; ///< ground accelerations a_i [L/T²], scale applied; one per time
    double dt_{0.0};             ///< sampling interval [T], see dt()
    std::string name_;           ///< label of the record, see name()

    /// Removes leading and trailing blanks (space, tab, CR, LF) from a line of text.
    ///
    /// The readers use it on every line. It is unrelated to the public trim(t_start, t_end),
    /// which windows a record.
    ///
    /// \param sv  the text
    /// \return a view of the same characters without the blanks, empty when sv holds only blanks
    static std::string_view strip(std::string_view sv)
    {
        const auto start = sv.find_first_not_of(" \t\r\n");
        if (start == std::string_view::npos)
            return {};
        const auto end = sv.find_last_not_of(" \t\r\n");
        return sv.substr(start, end - start + 1);
    }

    /// The number at the start of a value of a K-NET header line, as std::stod reads it.
    ///
    /// \param text  the value, after the key
    /// \param key   the header key, for the message
    /// \param path  the file, for the message
    /// \return the number
    /// \throws fall_n::Error of kind input when text does not start with a number in the range
    ///         of double
    static double
    knet_number(const std::string& text, std::string_view key, const std::filesystem::path& path)
    {
        try {
            return std::stod(text);
        } catch (const std::logic_error&) {
            // std::stod throws std::invalid_argument or std::out_of_range, both logic errors.
            throw Error{ErrorKind::input,
                        std::format("fall_n::bc::Accelerogram::from_knet: the {} value '{}' in "
                                    "'{}' is not a number",
                                    key, text, path.string())};
        }
    }

    /// Parses the first two whitespace-separated numbers of a line, the time and the
    /// acceleration.
    ///
    /// The second field runs to the end of the line, and std::from_chars reads its leading
    /// number, so further fields are ignored.
    ///
    /// \param sv  the line, already trimmed
    /// \param t   receives the time [T]
    /// \param a   receives the acceleration, unscaled
    /// \return true when both numbers parse; t and a may change even when it returns false
    static bool parse_two_columns(std::string_view sv, double& t, double& a)
    {
        // Find whitespace separator
        const auto sep = sv.find_first_of(" \t");
        if (sep == std::string_view::npos)
            return false;

        auto col1 = sv.substr(0, sep);
        auto rest = sv.substr(sep);
        auto col2_start = rest.find_first_not_of(" \t");
        if (col2_start == std::string_view::npos)
            return false;
        auto col2 = rest.substr(col2_start);

        // Trim trailing whitespace from col2
        auto col2_end = col2.find_last_not_of(" \t\r\n");
        if (col2_end != std::string_view::npos)
            col2 = col2.substr(0, col2_end + 1);

        auto r1 = std::from_chars(col1.data(), col1.data() + col1.size(), t);
        auto r2 = std::from_chars(col2.data(), col2.data() + col2.size(), a);
        return r1.ec == std::errc{} && r2.ec == std::errc{};
    }

    /// Appends the values of one COSMOS V2 data line, read as fields 10 characters wide
    /// (Fortran 8F10.x), each multiplied by scale.
    ///
    /// Every full field, and a shorter field at the end of the line, is trimmed and parsed with
    /// std::from_chars; an empty field or one without a leading number is skipped. A plain or E
    /// exponent form parses. A Fortran D exponent does not: 1.0D+02 reads as 1.0.
    ///
    /// \param line   one data line
    /// \param out    the values read so far; the new ones are appended
    /// \param scale  factor applied to each value [-]
    static void parse_data_line(const std::string& line, std::vector<double>& out, double scale)
    {
        // Fields of 10 characters, 8 per line, right-justified.
        const std::size_t field_width = 10;
        for (std::size_t col = 0; col + field_width <= line.size(); col += field_width) {
            auto field = std::string_view(line).substr(col, field_width);
            auto sv = strip(field);
            if (sv.empty())
                continue;

            double val = 0.0;
            auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
            if (ec == std::errc{})
                out.push_back(val * scale);
        }
        // A last field shorter than field_width
        std::size_t remainder_start = (line.size() / field_width) * field_width;
        if (remainder_start < line.size()) {
            auto field = std::string_view(line).substr(remainder_start);
            auto sv = strip(field);
            if (!sv.empty()) {
                double val = 0.0;
                auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
                if (ec == std::errc{})
                    out.push_back(val * scale);
            }
        }
    }
};

} // namespace fall_n::bc
