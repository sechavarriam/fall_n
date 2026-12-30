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
#include <format>
#include <iomanip>
#include <sstream>

#include <petscsys.h>

#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/util/log.hh>

namespace fall_n::io::vtk {

/// Name of the file that one rank writes for a snapshot of a model on several ranks.
///
/// \param filename  path of the snapshot, such as `out/dam_000010.vtu`
/// \param rank      rank that writes it [-]
/// \return the path with `_r<rank>` before the extension, such as `out/dam_000010_r3.vtu`
[[nodiscard]] inline std::string part_filename(const std::string& filename, int rank)
{
    const std::filesystem::path path{filename};
    const std::string name =
        std::format("{}_r{}{}", path.stem().string(), rank, path.extension().string());
    return (path.parent_path() / name).string();
}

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
///
/// On a model with several ranks the exporters write one file per rank (part_filename). The
/// writer registers the snapshots by their own names, on every rank, and write(comm) lists the
/// files of the ranks as the parts of each time.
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
        entries_.push_back({time, {vtu_filename}});
    }

    /// Registers a snapshot of several files at a time, each a `part` of it, so that a reader shows
    /// them together. A reader shows one of several files registered at the same time with add.
    ///
    /// \param time   time of the snapshot, physical time [T] or load parameter [-]
    /// \param files  paths of the files, any VTK XML files; without any, nothing is registered
    void add_parts(double time, std::vector<std::string> files)
    {
        if (!files.empty()) {
            entries_.push_back({time, std::move(files)});
        }
    }

    /// Writes `<base_path>.pvd` with every registered snapshot, in registration order.
    ///
    /// Creates the parent directory. Each file is written relative to the directory of the
    /// .pvd, or to the current directory when base_path has no directory part, and each time
    /// in fixed notation with eight decimals. Call it after the last snapshot is registered; a
    /// later call rewrites the file. Known limitation: when the file cannot be opened it
    /// logs an error (util::Level::error) and returns without throwing.
    ///
    /// \param comm  communicator of the model of the snapshots. On several ranks its rank 0 writes
    ///              the file, with one `part` per rank and file for each time, and the others
    ///              return
    /// \throws std::filesystem::filesystem_error when the directory cannot be created or a
    ///         relative path cannot be formed
    void write(MPI_Comm comm = PETSC_COMM_SELF) const
    {
        const int num_ranks = petsc::detail::num_ranks(comm);
        if (!petsc::detail::is_first_rank(comm)) {
            return;
        }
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

        // The path of a file relative to the directory of the .pvd
        const auto relative = [&parent](const std::string& filename) {
            return std::filesystem::relative(std::filesystem::path(filename),
                                             parent.empty() ? std::filesystem::current_path()
                                                            : parent)
                .string();
        };
        for (const auto& [t, files] : entries_) {
            const bool has_parts = files.size() > 1 || num_ranks > 1;
            int part = 0;
            for (const std::string& filename : files) {
                for (int rank = 0; rank < num_ranks; ++rank) {
                    ofs << "    <DataSet timestep=\"" << std::fixed << std::setprecision(8) << t;
                    if (has_parts) {
                        ofs << "\" part=\"" << part++;
                    }
                    ofs << "\" file=\""
                        << relative(num_ranks > 1 ? part_filename(filename, rank) : filename)
                        << "\"/>\n";
                }
            }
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
    /// (time, files) of each snapshot, in registration order.
    std::vector<std::pair<double, std::vector<std::string>>> entries_;
};

namespace detail {

/// Name of the file of this rank for a snapshot, and on rank 0 the index of those of all.
///
/// On one rank it is the name itself and nothing is written. On several, rank 0 writes next to
/// the snapshot `<stem>.pvd`, which ParaView opens as one data set.
///
/// \param filename  path of the snapshot
/// \param comm      communicator of the exported model
/// \return the path that this rank writes
[[nodiscard]] inline std::string open_part(const std::string& filename, MPI_Comm comm)
{
    if (petsc::detail::num_ranks(comm) == 1) {
        return filename;
    }
    PvdWriter index{std::filesystem::path{filename}.replace_extension().string()};
    index.add(0.0, filename);
    index.write(comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    return part_filename(filename, rank);
}

} // namespace detail

} // namespace fall_n::io::vtk
