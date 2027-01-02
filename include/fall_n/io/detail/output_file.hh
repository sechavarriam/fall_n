// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The output files of the library: io::detail::make_folder, io::detail::open_text and
/// io::detail::close_text. A file that cannot be written is an error that names it.

#include <filesystem>
#include <format>
#include <fstream>
#include <string_view>
#include <system_error>

#include <fall_n/Error.hh>

namespace fall_n::io::detail {

/// Creates the folder of a file, with those above it, when it is missing.
///
/// \param path    path of the file; without a folder part nothing is created
/// \param writer  qualified name of the function or class that writes, which starts the message
/// \throws fall_n::Error of kind io when the folder cannot be created
inline void make_folder(const std::filesystem::path& path, std::string_view writer)
{
    const std::filesystem::path folder = path.parent_path();
    if (folder.empty()) {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (error) {
        throw Error{ErrorKind::io, std::format("{}: cannot create the folder '{}': {}", writer,
                                               folder.string(), error.message())};
    }
}

/// Opens a text file for writing. Creates its folder and replaces an existing file.
///
/// \param path    path of the file
/// \param writer  qualified name of the function or class that writes, which starts the message
/// \throws fall_n::Error of kind io when the folder cannot be created or the file cannot be
///         opened
[[nodiscard]] inline std::ofstream open_text(const std::filesystem::path& path,
                                             std::string_view writer)
{
    make_folder(path, writer);
    std::ofstream out{path};
    if (!out) {
        throw Error{ErrorKind::io,
                    std::format("{}: cannot open '{}' for writing", writer, path.string())};
    }
    return out;
}

/// Closes a file of open_text and checks that everything reached it.
///
/// \param out     the file
/// \param path    path of the file, for the message
/// \param writer  qualified name of the function or class that writes, which starts the message
/// \throws fall_n::Error of kind io when a write failed, for instance on a full disk
inline void
close_text(std::ofstream& out, const std::filesystem::path& path, std::string_view writer)
{
    out.close();
    if (!out) {
        throw Error{ErrorKind::io, std::format("{}: '{}' is incomplete: a write to it failed",
                                               writer, path.string())};
    }
}

} // namespace fall_n::io::detail
