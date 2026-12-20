// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::vtk::PvdWriter, which writes a ParaView data collection (.pvd): the XML file that lists
/// VTK snapshot files with their times, so that ParaView plays them as a time series.

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>
#include <utility>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <sstream>

#include <petscsys.h>

#include <fall_n/util/log.hh>

namespace fall_n::io::vtk {

/// Writer of a ParaView data collection: snapshot files registered with their times, written
/// in one .pvd file.
///
/// The file reads, for two snapshots,
///
///     <?xml version="1.0"?>
///     <VTKFile type="Collection" version="0.1">
///       <Collection>
///         <DataSet timestep="0.00000000" file="run_000000.vtu"/>
///         <DataSet timestep="0.00100000" file="run_000001.vtu"/>
///       </Collection>
///     </VTKFile>
///
/// A snapshot may be any VTK XML file (.vtu, .vtp, .vtm). Typical use: build a writer with a
/// base path, write each snapshot at snapshot_filename(step) and register it with add, and
/// call write once after the last step.
class PvdWriter {
public:
    /// Writer of the collection `<base_path>.pvd`.
    ///
    /// \param base_path  path of the collection without extension; snapshot_filename names the
    ///                   snapshots `<base_path>_<step>.vtu` in the same directory
    explicit PvdWriter(std::string base_path) : base_path_{std::move(base_path)} {}

    /// Name of the snapshot of a step.
    ///
    /// \param step  step number [-]
    /// \return `<base_path>_<step>.vtu`, with the step zero-padded to six digits
    std::string snapshot_filename(PetscInt step) const
    {
        std::ostringstream oss;
        oss << base_path_ << "_" << std::setw(6) << std::setfill('0') << step << ".vtu";
        return oss.str();
    }

    /// Registers a snapshot file at a time; the order of the calls is the order of the file.
    ///
    /// \param time          time of the snapshot, physical time [T] or load parameter [-]
    /// \param vtu_filename  path of the snapshot, any VTK XML file
    void add(double time, const std::string& vtu_filename)
    {
        entries_.push_back({time, vtu_filename});
    }

    /// Writes `<base_path>.pvd` with every registered snapshot, in registration order.
    ///
    /// Creates the parent directory. Each file is written relative to the directory of the
    /// .pvd, or to the current directory when base_path has no directory part, and each time
    /// in fixed notation with eight decimals. Call it after the last snapshot is registered; a
    /// later call rewrites the file. Known limitation: when the file cannot be opened it
    /// logs an error (util::Level::error) and returns without throwing.
    ///
    /// \throws std::filesystem::filesystem_error when the directory cannot be created or a
    ///         relative path cannot be formed
    void write() const
    {
        std::string pvd_path = base_path_ + ".pvd";

        // Create parent directory if needed
        auto parent = std::filesystem::path(pvd_path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }

        std::ofstream ofs(pvd_path);
        if (!ofs) {
            util::error("io::vtk::PvdWriter", "cannot open {} for writing", pvd_path);
            return;
        }

        ofs << "<?xml version=\"1.0\"?>\n"
            << "<VTKFile type=\"Collection\" version=\"0.1\">\n"
            << "  <Collection>\n";

        for (const auto& [t, filename] : entries_) {
            // Path relative to the directory of the .pvd
            auto rel = std::filesystem::relative(std::filesystem::path(filename),
                                                 parent.empty() ? std::filesystem::current_path()
                                                                : parent);

            ofs << "    <DataSet timestep=\"" << std::fixed << std::setprecision(8) << t
                << "\" file=\"" << rel.string() << "\"/>\n";
        }

        ofs << "  </Collection>\n"
            << "</VTKFile>\n";

        ofs.close();
    }

    /// Number of registered snapshots [-].
    std::size_t num_steps() const { return entries_.size(); }

    /// Forgets every registered snapshot, so that the writer starts a collection over.
    void clear() { entries_.clear(); }

private:
    std::string base_path_; ///< path of the collection without extension
    std::vector<std::pair<double, std::string>> entries_; ///< (time, file) in registration order
};

} // namespace fall_n::io::vtk
